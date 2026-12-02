"""The ten access patterns from the proposal.

Every query is split into a pure `build_*` function that returns a filter or an
aggregation pipeline, and a `run_*` function that executes it. The split is
deliberate: the builders can be tested without a running server, and the
pipelines can be printed into the report and the slides exactly as the code
sends them.

Schema-version coexistence shows up in three places, and in each one the query
spans the versions rather than the data being migrated:

  Q3  the DP budget lives at config.epsilon (v1, v2) or config.dp.epsilon (v3)
  Q5  metric entries are {loss, acc} (v1) or {train_loss, val_acc} (v2, v3)
  Q10 reports a field-presence census across all three at once
"""

from __future__ import annotations

from typing import Any

from pymongo.database import Database

from registry.db import ARTIFACTS, RUNS

# Expressions that coalesce the two layouts. Used by several pipelines.
EPSILON_EXPR: dict[str, Any] = {"$ifNull": ["$config.dp.epsilon", "$config.epsilon"]}
METRIC_ACC_EXPR: dict[str, Any] = {"$ifNull": ["$$m.val_acc", "$$m.acc"]}
METRIC_LOSS_EXPR: dict[str, Any] = {"$ifNull": ["$$m.train_loss", "$$m.loss"]}


# --------------------------------------------------------------------- Q1
def build_q1(run_id: str) -> dict:
    """Fetch one run whole, by identifier."""
    return {"_id": run_id}


def run_q1(db: Database, run_id: str) -> dict | None:
    return db[RUNS].find_one(build_q1(run_id))


# --------------------------------------------------------------------- Q2
def build_q2(experiment_id: str, status: str | None = None) -> dict:
    """Runs in an experiment, optionally filtered by status."""
    f: dict[str, Any] = {"experiment_id": experiment_id}
    if status:
        f["status"] = status
    return f


def run_q2(db: Database, experiment_id: str, status: str | None = None, limit: int = 50):
    return list(
        db[RUNS]
        .find(build_q2(experiment_id, status), {"metrics": 0})
        .sort("created_at", -1)
        .limit(limit)
    )


# --------------------------------------------------------------------- Q3
def build_q3_epsilon(max_epsilon: float) -> dict:
    """Runs whose DP privacy budget is at or below a threshold.

    The $or spans both layouts, and each branch is served by its own partial
    index. A null epsilon means the run was not differentially private at all,
    so it must not match a numeric threshold; $lte already excludes null, but
    the $ne guard makes that explicit for a reader of the report.
    """
    return {
        "$or": [
            {"config.dp.epsilon": {"$lte": max_epsilon, "$ne": None}},
            {"config.epsilon": {"$lte": max_epsilon, "$ne": None}},
        ]
    }


def build_q3_nested(path: str, value: Any) -> dict:
    """Generic nested-field match, e.g. ('config.augment.policy', 'randaug')."""
    return {path: value}


def run_q3_epsilon(db: Database, max_epsilon: float, limit: int = 100):
    return list(db[RUNS].find(build_q3_epsilon(max_epsilon), {"metrics": 0}).limit(limit))


# --------------------------------------------------------------------- Q4
def build_q4(metric_path: str = "result.best_val_acc") -> list[dict]:
    """Best run per method by a chosen metric."""
    return [
        {"$match": {metric_path: {"$exists": True}}},
        {"$sort": {metric_path: -1}},
        {
            "$group": {
                "_id": "$method",
                "best_run": {"$first": "$_id"},
                "best_value": {"$first": f"${metric_path}"},
                "dataset": {"$first": "$dataset"},
                "runs_considered": {"$sum": 1},
            }
        },
        {"$sort": {"best_value": -1}},
    ]


def run_q4(db: Database, metric_path: str = "result.best_val_acc"):
    return list(db[RUNS].aggregate(build_q4(metric_path)))


# --------------------------------------------------------------------- Q5
def build_q5(run_id: str, last_n: int | None = None) -> list[dict]:
    """Metric trajectory for one run, normalised across schema versions.

    $map rewrites each entry into a common shape at read time. Nothing on disk
    changes: a v1 run still stores {loss, acc} after this query runs.
    """
    normalise = {
        "$map": {
            "input": {"$ifNull": ["$metrics", []]},
            "as": "m",
            "in": {
                "epoch": "$$m.epoch",
                "loss": METRIC_LOSS_EXPR,
                "acc": METRIC_ACC_EXPR,
            },
        }
    }
    trajectory: Any = normalise
    if last_n:
        trajectory = {"$slice": [normalise, -last_n]}
    return [
        {"$match": {"_id": run_id}},
        {
            "$project": {
                "method": 1,
                "schema_version": 1,
                "epochs_recorded": {"$size": {"$ifNull": ["$metrics", []]}},
                "trajectory": trajectory,
            }
        },
    ]


def run_q5(db: Database, run_id: str, last_n: int | None = None) -> dict | None:
    out = list(db[RUNS].aggregate(build_q5(run_id, last_n)))
    return out[0] if out else None


# --------------------------------------------------------------------- Q6
def build_q6(group_path: str = "config.optimizer", metric_path: str = "result.best_val_acc") -> list[dict]:
    """Group runs by a configuration value and aggregate a final metric."""
    return [
        {"$match": {group_path: {"$exists": True}, metric_path: {"$exists": True}}},
        {
            "$group": {
                "_id": f"${group_path}",
                "n": {"$sum": 1},
                "mean": {"$avg": f"${metric_path}"},
                "stddev": {"$stdDevSamp": f"${metric_path}"},
                "best": {"$max": f"${metric_path}"},
                "worst": {"$min": f"${metric_path}"},
            }
        },
        {"$sort": {"mean": -1}},
    ]


def build_q6_epsilon_buckets() -> list[dict]:
    """Accuracy against privacy budget, bucketed, spanning both DP layouts.

    This is the sweep comparison the report leads with: it reads two different
    document shapes, coalesces them with one expression, and buckets the
    result, all server-side.
    """
    return [
        {"$match": {"method": "dp_sgd", "result.best_val_acc": {"$exists": True}}},
        {"$addFields": {"epsilon": EPSILON_EXPR}},
        {
            "$bucket": {
                "groupBy": "$epsilon",
                "boundaries": [0, 1, 3, 8, 1e9],
                "default": "no_dp",
                "output": {
                    "n": {"$sum": 1},
                    "mean_acc": {"$avg": "$result.best_val_acc"},
                    "stddev_acc": {"$stdDevSamp": "$result.best_val_acc"},
                },
            }
        },
    ]


def run_q6(db: Database, group_path: str = "config.optimizer", metric_path: str = "result.best_val_acc"):
    return list(db[RUNS].aggregate(build_q6(group_path, metric_path)))


def run_q6_epsilon_buckets(db: Database):
    return list(db[RUNS].aggregate(build_q6_epsilon_buckets()))


# --------------------------------------------------------------------- Q7
def build_q7_absent(path: str) -> dict:
    """Runs where a field is absent entirely.

    Only meaningful when absence is first-class. In a wide relational table
    this is indistinguishable from a NULL that was written deliberately.
    """
    return {path: {"$exists": False}}


def run_q7_absent(db: Database, path: str, limit: int = 100):
    return list(db[RUNS].find(build_q7_absent(path), {"metrics": 0}).limit(limit))


def build_q7_census(paths: list[str]) -> list[dict]:
    """How many runs carry each of a set of fields. Quantifies the sparseness."""
    # Presence is tested with $type, not $ifNull. $ifNull treats a field that is
    # present with value null as if it were absent, which undercounts: a DP run
    # with no privacy accounting stores epsilon: null, and it still has the field.
    fields = {
        p.replace(".", "_"): {"$cond": [{"$ne": [{"$type": f"${p}"}, "missing"]}, 1, 0]}
        for p in paths
    }
    return [
        {"$group": {"_id": None, "total": {"$sum": 1}, **{k: {"$sum": v} for k, v in fields.items()}}},
        {"$project": {"_id": 0}},
    ]


def run_q7_census(db: Database, paths: list[str]) -> dict:
    out = list(db[RUNS].aggregate(build_q7_census(paths)))
    return out[0] if out else {}


# --------------------------------------------------------------------- Q8
def build_q8(experiment_id: str | None = None) -> list[dict]:
    """Count runs by status, optionally within one experiment."""
    pipeline: list[dict] = []
    if experiment_id:
        pipeline.append({"$match": {"experiment_id": experiment_id}})
    pipeline += [
        {"$group": {"_id": {"experiment": "$experiment_id", "status": "$status"}, "n": {"$sum": 1}}},
        {"$sort": {"_id.experiment": 1, "_id.status": 1}},
    ]
    return pipeline


def run_q8(db: Database, experiment_id: str | None = None):
    return list(db[RUNS].aggregate(build_q8(experiment_id)))


# --------------------------------------------------------------------- Q9
def build_q9(run_id: str) -> dict:
    """Artifacts belonging to a run. The one place a reference is followed."""
    return {"run_id": run_id}


def run_q9(db: Database, run_id: str):
    return list(db[ARTIFACTS].find(build_q9(run_id)).sort("created_at", 1))


# --------------------------------------------------------------------- Q10
def build_q10() -> list[dict]:
    """Compare across coexisting schema versions in a single pass.

    Reports, per schema version: how many runs, how many carry the old metric
    names versus the new, and where the DP budget lives. A relational schema
    could not answer this without the migration having already happened.
    """
    return [
        {
            "$group": {
                "_id": "$schema_version",
                "runs": {"$sum": 1},
                "old_metric_names": {
                    "$sum": {
                        "$cond": [
                            {"$ifNull": [{"$arrayElemAt": ["$metrics.acc", 0]}, False]}, 1, 0,
                        ]
                    }
                },
                "new_metric_names": {
                    "$sum": {
                        "$cond": [
                            {"$ifNull": [{"$arrayElemAt": ["$metrics.val_acc", 0]}, False]}, 1, 0,
                        ]
                    }
                },
                # Layout is detected from a field that is always present for DP
                # runs, using $type so a null epsilon still counts as present.
                "dp_flat": {"$sum": {"$cond": [
                    {"$ne": [{"$type": "$config.noise_multiplier"}, "missing"]}, 1, 0]}},
                "dp_nested": {"$sum": {"$cond": [
                    {"$ne": [{"$type": "$config.dp"}, "missing"]}, 1, 0]}},
                # Checked per layout. Chaining through $ifNull would fall past a
                # v3 null into the absent v1 field and report "missing".
                "dp_null_epsilon": {"$sum": {"$cond": [
                    {"$or": [
                        {"$eq": [{"$type": "$config.dp.epsilon"}, "null"]},
                        {"$eq": [{"$type": "$config.epsilon"}, "null"]},
                    ]}, 1, 0]}},
                "with_environment": {"$sum": {"$cond": [
                    {"$ne": [{"$type": "$environment"}, "missing"]}, 1, 0]}},
            }
        },
        {"$sort": {"_id": 1}},
    ]


def run_q10(db: Database):
    return list(db[RUNS].aggregate(build_q10()))


# ------------------------------------------------------------------ writes
def insert_run(db: Database, doc: dict) -> str:
    return db[RUNS].insert_one(doc).inserted_id


def append_metric(db: Database, run_id: str, entry: dict) -> int:
    """Append one epoch without reading the document first.

    This is the write pattern the embedded array is chosen for: a single
    atomic $push, no read-modify-write, no transaction.
    """
    res = db[RUNS].update_one({"_id": run_id}, {"$push": {"metrics": entry}})
    return res.modified_count


def finish_run(db: Database, run_id: str, result: dict, finished_at: str) -> int:
    res = db[RUNS].update_one(
        {"_id": run_id},
        {"$set": {"status": "completed", "result": result, "finished_at": finished_at}},
    )
    return res.modified_count


QUERY_CATALOG = {
    "Q1": ("Fetch one run whole by identifier", build_q1),
    "Q2": ("List runs in an experiment, newest first, filtered by status", build_q2),
    "Q3": ("Find runs matching a nested method-specific field", build_q3_epsilon),
    "Q4": ("Best run per method by a chosen metric", build_q4),
    "Q5": ("Metric trajectory for one run, normalised across versions", build_q5),
    "Q6": ("Group runs by a configuration value and aggregate a metric", build_q6),
    "Q7": ("Find runs where a field is absent entirely", build_q7_absent),
    "Q8": ("Count runs by status within an experiment", build_q8),
    "Q9": ("List artifacts belonging to a run", build_q9),
    "Q10": ("Compare across coexisting schema versions", build_q10),
}


# ------------------------------------------------------------- sparsity
def build_sparsity() -> list[dict]:
    """The sparsity of the configuration space, computed by the database.

    Turns each config into its list of keys with $objectToArray, then counts the
    distinct keys across the collection and the average number per run. This is
    the figure a relational wide table would have to pay for in NULL columns.
    """
    return [
        {"$project": {"keys": {"$map": {"input": {"$objectToArray": "$config"},
                                         "as": "kv", "in": "$$kv.k"}}}},
        {"$facet": {
            "per_run": [{"$group": {"_id": None, "runs": {"$sum": 1},
                                    "avg_fields": {"$avg": {"$size": "$keys"}}}}],
            "distinct": [{"$unwind": "$keys"}, {"$group": {"_id": "$keys"}}, {"$count": "n"}],
        }},
    ]


def run_sparsity(db: Database) -> dict:
    out = list(db[RUNS].aggregate(build_sparsity()))
    if not out or not out[0]["per_run"]:
        return {"runs": 0, "distinct_config_fields": 0, "avg_config_fields_per_run": 0.0, "sparsity": 0.0}
    per = out[0]["per_run"][0]
    distinct = out[0]["distinct"][0]["n"] if out[0]["distinct"] else 0
    avg = per["avg_fields"]
    return {
        "runs": per["runs"],
        "distinct_config_fields": distinct,
        "avg_config_fields_per_run": round(avg, 2),
        "sparsity": round(1 - avg / distinct, 3) if distinct else 0.0,
    }


# --------------------------------------------------------------- explain
def _walk(node: Any, key: str, acc: list) -> list:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                acc.append(v)
            else:
                _walk(v, key, acc)
    elif isinstance(node, list):
        for v in node:
            _walk(v, key, acc)
    return acc


def explain_find(db: Database, filt: dict) -> dict:
    """Execution stats for a find, in a form small enough to put on a slide."""
    raw = db.command("explain", {"find": RUNS, "filter": filt}, verbosity="executionStats")
    plan = raw.get("queryPlanner", {}).get("winningPlan", {})
    stats = raw.get("executionStats", {})
    return {
        "stages": _walk(plan, "stage", []),
        "indexes_used": sorted(set(_walk(plan, "indexName", []))),
        "returned": stats.get("nReturned"),
        "keys_examined": stats.get("totalKeysExamined"),
        "docs_examined": stats.get("totalDocsExamined"),
        "millis": stats.get("executionTimeMillis"),
    }


def delete_run(db: Database, run_id: str) -> dict:
    """Delete a run and the artifacts that reference it."""
    r = db[RUNS].delete_one({"_id": run_id}).deleted_count
    a = db[ARTIFACTS].delete_many({"run_id": run_id}).deleted_count
    return {"runs_deleted": r, "artifacts_deleted": a}
