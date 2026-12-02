"""Index definitions.

The partial and sparse indexes are the point of this module, and the part of
the design worth defending in the report. A full index on a nested path would
store an entry for every document, including the large majority that do not
have the field at all. Partial and sparse indexes only cover the documents
that do, which is what makes an open-ended attribute space affordable to
index: the cost of indexing a method-specific field scales with the number of
runs of that method, not with the size of the collection.
"""

from __future__ import annotations

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database

from registry.db import ARTIFACTS, EXPERIMENTS, METHOD_SCHEMAS, RUNS, coll_stats

# (collection, keys, options). Options mirror create_index kwargs.
INDEX_SPECS: list[tuple[str, list[tuple[str, int]], dict]] = [
    # Q2: runs within an experiment, newest first.
    (RUNS, [("experiment_id", ASCENDING), ("created_at", DESCENDING)], {"name": "exp_created"}),

    # Q8: progress counts by status within an experiment.
    (RUNS, [("status", ASCENDING), ("experiment_id", ASCENDING)], {"name": "status_exp"}),

    # Q4: best run per method by its headline metric.
    (RUNS, [("method", ASCENDING), ("result.best_val_acc", DESCENDING)],
     {"name": "method_best_acc",
      "partialFilterExpression": {"result.best_val_acc": {"$exists": True}}}),

    # Q3 (v3 layout): DP budget after the parameters moved under config.dp.
    (RUNS, [("config.dp.epsilon", ASCENDING)],
     {"name": "dp_epsilon_v3",
      "partialFilterExpression": {"config.dp.epsilon": {"$exists": True}}}),

    # Q3 (v1/v2 layout): the same budget while it still sat flat on config.
    (RUNS, [("config.epsilon", ASCENDING)],
     {"name": "dp_epsilon_v1v2",
      "partialFilterExpression": {"config.epsilon": {"$exists": True}}}),

    # Q3/Q7 for the attack family: a field only a minority of runs carry.
    (RUNS, [("config.shadow_models", ASCENDING)],
     {"name": "shadow_models_sparse", "sparse": True}),

    # Q7: locating evaluation-only runs, which have no metric history.
    (RUNS, [("method", ASCENDING), ("schema_version", ASCENDING)], {"name": "method_version"}),

    # Q9: artifacts for one run.
    (ARTIFACTS, [("run_id", ASCENDING)], {"name": "artifact_run"}),

    (EXPERIMENTS, [("primary_family", ASCENDING)], {"name": "exp_family"}),
    (METHOD_SCHEMAS, [("method", ASCENDING), ("schema_version", ASCENDING)],
     {"name": "schema_lookup", "unique": True}),
]

# Indexes the evaluation drops and recreates to show their effect.
TOGGLEABLE = ("dp_epsilon_v3", "dp_epsilon_v1v2", "shadow_models_sparse")


def ensure_indexes(db: Database, verbose: bool = True) -> list[str]:
    created = []
    for coll, keys, opts in INDEX_SPECS:
        name = db[coll].create_index(keys, **opts)
        created.append(f"{coll}.{name}")
        if verbose:
            print(f"  ensured {coll}.{name}")
    return created


def drop_toggleable(db: Database) -> list[str]:
    """Drop only the indexes the benchmark toggles, leaving the rest intact."""
    dropped = []
    existing = set(db[RUNS].index_information())
    for name in TOGGLEABLE:
        if name in existing:
            db[RUNS].drop_index(name)
            dropped.append(name)
    return dropped


def index_sizes(db: Database) -> dict[str, int]:
    """Per-index storage, in bytes. Used to show what a partial index saves."""
    return dict(coll_stats(db, RUNS).get("indexSizes", {}))
