"""Correctness tests against a live MongoDB.

Every test compares what the database returns with an independent Python
computation over the same seeded data. That catches a query that is *wrong*,
not merely one whose output changed, which is how the null-versus-absent bug in
the first version of the schema census was found.

Runs in its own database (registry_test) and drops it afterwards, so it never
touches the demo data.

    pytest -q
"""

from __future__ import annotations

import statistics
import threading
import uuid
from collections import Counter

import pytest

from registry import queries as Q
from registry.db import get_client, get_db
from registry.generate import generate, summarize
from registry.load import load

TEST_DB = "registry_test"
N = 10_000
SEED = 0


def eps_of(run: dict):
    c = run["config"]
    return c["dp"]["epsilon"] if "dp" in c else c.get("epsilon")


@pytest.fixture(scope="session")
def db():
    try:
        get_client().admin.command("ping")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"MongoDB not reachable: {exc}")
    load(N, seed=SEED, drop=True, quiet=True, db_name=TEST_DB)
    yield get_db(name=TEST_DB)
    get_client().drop_database(TEST_DB)


@pytest.fixture(scope="session")
def data():
    return generate(N, seed=SEED)


@pytest.fixture(scope="session")
def runs(data):
    return data["runs"]


# ------------------------------------------------------------------ shape
def test_counts_match_generator(db, runs):
    assert db.runs.count_documents({}) == N
    got = {r["_id"]: r["n"] for r in db.runs.aggregate(
        [{"$group": {"_id": "$method", "n": {"$sum": 1}}}])}
    assert got == dict(Counter(r["method"] for r in runs))


def test_sparsity_computed_in_database_matches_python(db, data):
    expected = summarize(data)
    got = Q.run_sparsity(db)
    assert got["distinct_config_fields"] == expected["distinct_config_fields"]
    assert got["avg_config_fields_per_run"] == pytest.approx(expected["avg_config_fields_per_run"], abs=0.01)
    assert got["sparsity"] == pytest.approx(expected["sparsity"], abs=0.001)


# ------------------------------------------------------------------- Q1-Q2
def test_q1_returns_run_whole(db, runs):
    want = runs[1234]
    assert Q.run_q1(db, want["_id"]) == want


def test_q2_filters_and_sorts(db, runs):
    got = Q.run_q2(db, "exp_dp_sweep", "completed", limit=100_000)
    want = [r for r in runs if r["experiment_id"] == "exp_dp_sweep" and r["status"] == "completed"]
    assert len(got) == len(want)
    stamps = [r["created_at"] for r in got]
    assert stamps == sorted(stamps, reverse=True)
    assert all("metrics" not in r for r in got)


# ---------------------------------------------------------------------- Q3
def test_q3_epsilon_spans_both_layouts(db, runs):
    got = {r["_id"] for r in Q.run_q3_epsilon(db, 1.0, limit=100_000)}
    want = {r["_id"] for r in runs if eps_of(r) is not None and eps_of(r) <= 1.0}
    assert got == want
    versions = {r["schema_version"] for r in runs if r["_id"] in want}
    assert versions == {1, 2, 3}, "the match must include flat (v1/v2) and nested (v3) runs"


def test_q3_uses_partial_indexes(db):
    plan = Q.explain_find(db, Q.build_q3_epsilon(1.0))
    assert "COLLSCAN" not in plan["stages"]
    assert "IXSCAN" in plan["stages"]
    assert {"dp_epsilon_v3", "dp_epsilon_v1v2"} <= set(plan["indexes_used"])
    assert plan["docs_examined"] == plan["returned"], "no wasted fetches"


# ---------------------------------------------------------------------- Q4
def test_q4_best_per_method(db, runs):
    want: dict[str, float] = {}
    for r in runs:
        v = r.get("result", {}).get("best_val_acc")
        if v is not None:
            want[r["method"]] = max(want.get(r["method"], 0.0), v)
    got = {r["_id"]: r["best_value"] for r in Q.run_q4(db)}
    assert got == want


# ---------------------------------------------------------------------- Q5
@pytest.mark.parametrize("version,loss_key,acc_key", [(1, "loss", "acc"), (3, "train_loss", "val_acc")])
def test_q5_normalises_metric_names(db, runs, version, loss_key, acc_key):
    run = next(r for r in runs if r["schema_version"] == version and r.get("metrics"))
    got = Q.run_q5(db, run["_id"])
    want = [{"epoch": m["epoch"], "loss": m[loss_key], "acc": m[acc_key]} for m in run["metrics"]]
    assert got["trajectory"] == want
    assert got["epochs_recorded"] == len(run["metrics"])
    # Normalisation happened at read time only; the stored document is unchanged.
    assert Q.run_q1(db, run["_id"])["metrics"][0].keys() == run["metrics"][0].keys()


def test_q5_last_n(db, runs):
    run = next(r for r in runs if r.get("metrics") and len(r["metrics"]) > 5)
    got = Q.run_q5(db, run["_id"], last_n=3)
    assert [p["epoch"] for p in got["trajectory"]] == [m["epoch"] for m in run["metrics"][-3:]]


# ---------------------------------------------------------------------- Q6
def _bucket(eps):
    if eps is None:
        return "no_dp"
    for lo, hi in ((0, 1), (1, 3), (3, 8), (8, 1e9)):
        if lo <= eps < hi:
            return lo
    return "no_dp"


def test_q6_epsilon_buckets_match_and_trend(db, runs):
    groups: dict = {}
    for r in runs:
        if r["method"] == "dp_sgd" and "best_val_acc" in r.get("result", {}):
            groups.setdefault(_bucket(eps_of(r)), []).append(r["result"]["best_val_acc"])
    got = {r["_id"]: r for r in Q.run_q6_epsilon_buckets(db)}
    assert set(got) == set(groups)
    for k, vals in groups.items():
        assert got[k]["n"] == len(vals)
        assert got[k]["mean_acc"] == pytest.approx(statistics.mean(vals), rel=1e-9)
    means = [got[k]["mean_acc"] for k in (0, 1, 3, 8, "no_dp")]
    assert means == sorted(means), "accuracy should rise as the privacy budget loosens"


def test_q6_group_by_non_iid_alpha(db, runs):
    groups: dict = {}
    for r in runs:
        if r["method"] == "fedavg" and "result" in r:
            groups.setdefault(r["config"]["non_iid_alpha"], []).append(r["result"]["best_round_acc"])
    got = {r["_id"]: r for r in Q.run_q6(db, "config.non_iid_alpha", "result.best_round_acc")}
    for alpha, vals in groups.items():
        assert got[alpha]["n"] == len(vals)
        assert got[alpha]["mean"] == pytest.approx(statistics.mean(vals), rel=1e-9)


# ---------------------------------------------------------------------- Q7
def test_q7_absent_metrics_are_exactly_the_evaluation_families(db, runs):
    filt = Q.build_q7_absent("metrics")
    assert db.runs.count_documents(filt) == sum(1 for r in runs if "metrics" not in r)
    assert set(db.runs.distinct("method", filt)) == {"retrieval_eval", "mia_shadow"}


def test_null_epsilon_counts_as_present_not_absent(db, runs):
    """The bug the first census had: a field that is present with value null
    is not the same as a field that is absent."""
    present = sum(1 for r in runs if "epsilon" in r["config"])
    census = Q.run_q7_census(db, ["config.epsilon"])
    assert census["config_epsilon"] == present
    non_null = db.runs.count_documents({"config.epsilon": {"$ne": None}})
    assert non_null < present, "a non-null test undercounts runs that recorded epsilon as null"


# ---------------------------------------------------------------- Q8-Q10
def test_q8_status_counts(db, runs):
    want = Counter((r["experiment_id"], r["status"]) for r in runs)
    got = {(r["_id"]["experiment"], r["_id"]["status"]): r["n"] for r in Q.run_q8(db)}
    assert got == dict(want)


def test_q9_artifacts(db, data):
    by_run = Counter(a["run_id"] for a in data["artifacts"])
    run_id, n = by_run.most_common(1)[0]
    assert len(Q.run_q9(db, run_id)) == n


def test_q10_schema_census(db, runs):
    got = {r["_id"]: r for r in Q.run_q10(db)}
    for v in (1, 2, 3):
        rv = [r for r in runs if r["schema_version"] == v]
        assert got[v]["runs"] == len(rv)
        assert got[v]["dp_flat"] == sum(1 for r in rv if "noise_multiplier" in r["config"])
        assert got[v]["dp_nested"] == sum(1 for r in rv if "dp" in r["config"])
        assert got[v]["dp_null_epsilon"] == sum(
            1 for r in rv if r["method"] == "dp_sgd" and eps_of(r) is None)
        assert got[v]["with_environment"] == sum(1 for r in rv if "environment" in r)


# ------------------------------------------------------------------ writes
def test_write_lifecycle_with_an_undeclared_method(db):
    run_id = f"run_test_{uuid.uuid4().hex[:8]}"
    doc = {"_id": run_id, "experiment_id": "exp_new", "method": "quantum_annealer",
           "dataset": "synthetic", "status": "running", "created_at": "2026-12-01T10:00:00Z",
           "schema_version": 3, "config": {"qubits": 64, "anneal": {"t_max": 20, "schedule": "linear"}}}
    Q.insert_run(db, doc)
    assert db.runs.count_documents(Q.build_q3_nested("config.anneal.schedule", "linear")) == 1

    for e in range(1, 4):
        assert Q.append_metric(db, run_id, {"epoch": e, "train_loss": 1.0 / e, "val_acc": 0.2 * e}) == 1
    assert len(Q.run_q1(db, run_id)["metrics"]) == 3

    assert Q.finish_run(db, run_id, {"best_val_acc": 0.6}, "2026-12-01T11:00:00Z") == 1
    assert Q.run_q1(db, run_id)["status"] == "completed"

    assert Q.delete_run(db, run_id)["runs_deleted"] == 1
    assert Q.run_q1(db, run_id) is None


def test_concurrent_appends_lose_nothing(db):
    """$push is atomic per document, so parallel writers never clobber each other."""
    run_id = f"run_conc_{uuid.uuid4().hex[:8]}"
    Q.insert_run(db, {"_id": run_id, "experiment_id": "exp_new", "method": "dp_sgd",
                      "status": "running", "schema_version": 3, "config": {}})
    writers, each = 8, 25

    def push(w):
        for i in range(each):
            Q.append_metric(db, run_id, {"epoch": w * 1000 + i, "train_loss": 0.0, "val_acc": 0.0})

    threads = [threading.Thread(target=push, args=(w,)) for w in range(writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(Q.run_q1(db, run_id)["metrics"]) == writers * each
    Q.delete_run(db, run_id)
