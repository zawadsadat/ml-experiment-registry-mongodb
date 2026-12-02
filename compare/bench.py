"""Benchmark: MongoDB against three PostgreSQL designs, on identical data.

Every query is answered by four systems (mongo, jsonb, eav, wide) and checked
against a reference answer computed in Python from the same seeded data. A
system's timing is only meaningful if its answer is correct, so correctness is
reported next to every number.

    python -m compare.bench                          # 10k runs, all systems
    python -m compare.bench --sizes 1000,10000,50000
    python -m compare.bench --systems jsonb,eav,wide # skip MongoDB

Writes results/bench_<N>.json and results/bench_<N>.md.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from compare import pg
from registry.generate import generate

ALL_SYSTEMS = ("mongo", "jsonb", "eav", "wide")
BUCKETS = ("0", "1", "3", "8", "no_dp")
MONGO_BENCH_DB = "registry_bench"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MULTI = {"method": "dp_sgd", "optimizer": "adam", "batch_size": 64, "max_eps": 3.0}
NEW_METHOD_CONFIG = {"qubits": 64, "anneal": {"t_max": 20, "schedule": "linear"}}


# ------------------------------------------------------------- reference
def eps_of(r: dict):
    c = r["config"]
    return c["dp"]["epsilon"] if "dp" in c else c.get("epsilon")


def bucket(eps) -> str:
    if eps is None:
        return "no_dp"
    for lo, hi in ((0, 1), (1, 3), (3, 8), (8, 1e9)):
        if lo <= eps < hi:
            return str(lo)
    return "no_dp"


class Reference:
    """Ground truth, computed directly from the generated documents."""

    def __init__(self, runs: list[dict]):
        self.runs = runs
        self.by_id = {r["_id"]: r for r in runs}

    def eps_filter(self, mx: float) -> list[str]:
        return sorted(r["_id"] for r in self.runs if eps_of(r) is not None and eps_of(r) <= mx)

    def multi_filter(self) -> list[str]:
        out = []
        for r in self.runs:
            c, e = r["config"], eps_of(r)
            if (r["method"] == MULTI["method"] and c.get("optimizer") == MULTI["optimizer"]
                    and c.get("batch_size") == MULTI["batch_size"] and e is not None and e <= MULTI["max_eps"]):
                out.append(r["_id"])
        return sorted(out)

    def eps_buckets(self) -> dict:
        g: dict[str, list[float]] = {}
        for r in self.runs:
            if r["method"] == "dp_sgd" and "best_val_acc" in r.get("result", {}):
                g.setdefault(bucket(eps_of(r)), []).append(r["result"]["best_val_acc"])
        return {k: (len(v), statistics.mean(v)) for k, v in g.items()}

    def trajectory(self, run_id: str) -> list[tuple]:
        out = []
        for m in self.by_id[run_id].get("metrics", []):
            out.append((m["epoch"], m.get("train_loss", m.get("loss")), m.get("val_acc", m.get("acc"))))
        return out

    def absent_metrics(self) -> int:
        return sum(1 for r in self.runs if "metrics" not in r)

    def null_epsilon(self) -> int:
        return sum(1 for r in self.runs if r["method"] == "dp_sgd" and eps_of(r) is None)


# --------------------------------------------------------------- systems
class Mongo:
    name = "mongo"

    def __init__(self, durability: str = "default"):
        from pymongo import WriteConcern
        from registry.db import get_db
        from registry import queries as Q
        self.Q = Q
        db = get_db(name=MONGO_BENCH_DB)
        if durability == "relaxed":
            # Acknowledge once applied in memory; the journal is flushed every
            # 100 ms in the background. The analogue of synchronous_commit=off.
            db = db.with_options(write_concern=WriteConcern(w=1, j=False))
        self.db = db

    def load(self, n: int, seed: int) -> float:
        """Returns insert + index seconds, excluding data generation, so the
        number is comparable with the Postgres loads (which get pre-generated runs)."""
        from registry.load import load
        stats = load(n, seed=seed, drop=True, quiet=True, db_name=MONGO_BENCH_DB)
        return stats["load_seconds"] + stats["index_seconds"]

    def size_bytes(self) -> int:
        from registry.db import coll_stats
        # Force a WiredTiger checkpoint first. Straight after a bulk load most
        # data is still in the cache and the journal, so storageSize depends on
        # when the last background checkpoint happened (every 60 s).
        self.db.client.admin.command("fsync")
        s = coll_stats(self.db, "runs")
        return int(s.get("storageSize", 0)) + sum(s.get("indexSizes", {}).values())

    def point_read(self, run_id):
        return self.db.runs.find_one({"_id": run_id})

    def eps_filter(self, mx):
        return sorted(d["_id"] for d in self.db.runs.find(self.Q.build_q3_epsilon(mx), {"_id": 1}).batch_size(100_000))

    def multi_filter(self):
        f = {"method": MULTI["method"], "config.optimizer": MULTI["optimizer"],
             "config.batch_size": MULTI["batch_size"], **self.Q.build_q3_epsilon(MULTI["max_eps"])}
        return sorted(d["_id"] for d in self.db.runs.find(f, {"_id": 1}).batch_size(100_000))

    def eps_buckets(self):
        out = {}
        for r in self.Q.run_q6_epsilon_buckets(self.db):
            k = "no_dp" if r["_id"] == "no_dp" else str(int(r["_id"]))
            out[k] = (r["n"], r["mean_acc"])
        return out

    def trajectory(self, run_id):
        res = self.Q.run_q5(self.db, run_id)
        return [(p["epoch"], p["loss"], p["acc"]) for p in res["trajectory"]]

    def absent_metrics(self):
        return self.db.runs.count_documents({"metrics": {"$exists": False}})

    def null_epsilon(self):
        return self.db.runs.count_documents({"$or": [
            {"config.epsilon": {"$type": "null"}}, {"config.dp.epsilon": {"$type": "null"}}]})

    def plan(self, which: str) -> list[str]:
        f = self.Q.build_q3_epsilon(1.0) if which == "eps" else {
            "method": MULTI["method"], "config.optimizer": MULTI["optimizer"],
            "config.batch_size": MULTI["batch_size"], **self.Q.build_q3_epsilon(MULTI["max_eps"])}
        return self.Q.explain_find(self.db, f)["stages"]

    # writes
    def make_run(self, run_id: str) -> None:
        self.db.runs.insert_one({"_id": run_id, "experiment_id": "exp_bench", "method": "dp_sgd",
                                 "status": "running", "created_at": "2026-12-01T00:00:00Z",
                                 "schema_version": 3, "config": {"lr": 0.01}})

    def append(self, run_id: str, e: dict) -> None:
        self.Q.append_metric(self.db, run_id, e)

    def drop_run(self, run_id: str) -> None:
        self.db.runs.delete_one({"_id": run_id})

    def insert_new_method(self, run_id: str) -> bool:
        self.db.runs.insert_one({"_id": run_id, "experiment_id": "exp_bench", "method": "quantum_annealer",
                                 "status": "running", "created_at": "2026-12-01T00:00:00Z",
                                 "schema_version": 3, "config": NEW_METHOD_CONFIG})
        return False  # no schema change needed

    def undo_new_method(self, run_id: str) -> None:
        self.drop_run(run_id)


class PgBase:
    name = "pg"

    def __init__(self, conn):
        self.conn = conn

    def _ids(self, sql: str, params=()) -> list[str]:
        return sorted(r[0] for r in self.conn.execute(sql, params).fetchall())

    def _buckets(self, sql: str) -> dict:
        return {r[0]: (r[1], float(r[2])) for r in self.conn.execute(sql).fetchall()}

    def plan(self, which: str) -> list[str]:
        sql, params = self.plan_sql(which)
        raw = self.conn.execute("EXPLAIN (FORMAT JSON) " + sql, params).fetchone()[0]
        nodes: list[str] = []

        def walk(n):
            label = n["Node Type"] + (f" ({n['Index Name']})" if "Index Name" in n else "")
            nodes.append(label)
            for c in n.get("Plans", []):
                walk(c)
        walk(raw[0]["Plan"])
        return nodes


BUCKET_CASE = """CASE WHEN eps IS NULL THEN 'no_dp' WHEN eps < 1 THEN '0'
                      WHEN eps < 3 THEN '1' WHEN eps < 8 THEN '3' ELSE '8' END"""


class Jsonb(PgBase):
    name = "jsonb"
    EPS = """((config ? 'epsilon' AND (config->>'epsilon')::float8 <= %(mx)s)
           OR (config ? 'dp' AND (config->'dp'->>'epsilon')::float8 <= %(mx)s))"""

    def load(self, runs):
        pg.load_jsonb(self.conn, runs)

    def point_read(self, run_id):
        cur = self.conn.execute("SELECT * FROM runs_jsonb WHERE id = %s", (run_id,))
        row = cur.fetchone()
        cols = [d.name for d in cur.description]
        doc = {k: v for k, v in zip(cols, row) if v is not None}
        doc["_id"] = doc.pop("id")
        return doc

    def eps_filter(self, mx):
        return self._ids(f"SELECT id FROM runs_jsonb WHERE {self.EPS}", {"mx": mx})

    def multi_filter(self):
        return self._ids(
            f"""SELECT id FROM runs_jsonb WHERE method = %(m)s AND config @> %(c)s::jsonb AND {self.EPS}""",
            {"m": MULTI["method"], "mx": MULTI["max_eps"],
             "c": json.dumps({"optimizer": MULTI["optimizer"], "batch_size": MULTI["batch_size"]})})

    def eps_buckets(self):
        return self._buckets(f"""
            WITH t AS (
              SELECT COALESCE((config->'dp'->>'epsilon')::float8, (config->>'epsilon')::float8) AS eps,
                     (result->>'best_val_acc')::float8 AS acc
              FROM runs_jsonb WHERE method = 'dp_sgd' AND result ? 'best_val_acc')
            SELECT {BUCKET_CASE} AS b, count(*), avg(acc) FROM t GROUP BY 1""")

    def trajectory(self, run_id):
        return [tuple(r) for r in self.conn.execute("""
            SELECT (e->>'epoch')::int,
                   COALESCE((e->>'train_loss')::float8, (e->>'loss')::float8),
                   COALESCE((e->>'val_acc')::float8, (e->>'acc')::float8)
            FROM runs_jsonb r, jsonb_array_elements(r.metrics) WITH ORDINALITY AS t(e, ord)
            WHERE r.id = %s ORDER BY ord""", (run_id,)).fetchall()]

    def absent_metrics(self):
        return self.conn.execute("SELECT count(*) FROM runs_jsonb WHERE metrics IS NULL").fetchone()[0]

    def null_epsilon(self):
        return self.conn.execute("""SELECT count(*) FROM runs_jsonb
            WHERE jsonb_typeof(config->'epsilon') = 'null'
               OR jsonb_typeof(config->'dp'->'epsilon') = 'null'""").fetchone()[0]

    def plan_sql(self, which):
        if which == "eps":
            return f"SELECT id FROM runs_jsonb WHERE {self.EPS}", {"mx": 1.0}
        return (f"SELECT id FROM runs_jsonb WHERE method = %(m)s AND config @> %(c)s::jsonb AND {self.EPS}",
                {"m": MULTI["method"], "mx": MULTI["max_eps"],
                 "c": json.dumps({"optimizer": MULTI["optimizer"], "batch_size": MULTI["batch_size"]})})

    def make_run(self, run_id):
        self.conn.execute("""INSERT INTO runs_jsonb (id, experiment_id, method, status, created_at,
            schema_version, config) VALUES (%s,'exp_bench','dp_sgd','running','2026-12-01T00:00:00Z',3,'{"lr":0.01}')""",
                          (run_id,))

    def append(self, run_id, e):
        self.conn.execute("UPDATE runs_jsonb SET metrics = COALESCE(metrics, '[]'::jsonb) || %s::jsonb WHERE id = %s",
                          (json.dumps([e]), run_id))

    def drop_run(self, run_id):
        self.conn.execute("DELETE FROM runs_jsonb WHERE id = %s", (run_id,))

    def insert_new_method(self, run_id):
        self.conn.execute("""INSERT INTO runs_jsonb (id, experiment_id, method, status, created_at,
            schema_version, config) VALUES (%s,'exp_bench','quantum_annealer','running','2026-12-01T00:00:00Z',3,%s::jsonb)""",
                          (run_id, json.dumps(NEW_METHOD_CONFIG)))
        return False

    def undo_new_method(self, run_id):
        self.drop_run(run_id)


class Eav(PgBase):
    name = "eav"

    def load(self, runs):
        pg.load_eav(self.conn, runs)

    def point_read(self, run_id):
        row = self.conn.execute("""
            SELECT r.id, r.experiment_id, r.method, r.dataset, r.status, r.created_at, r.finished_at,
                   r.schema_version,
                   a.sections, a.keys, a.texts, a.nums, m.epochs, m.keys, m.vals
            FROM eav_runs r
            LEFT JOIN LATERAL (SELECT array_agg(section) AS sections, array_agg(key) AS keys,
                                      array_agg(value_text) AS texts, array_agg(value_num) AS nums
                               FROM eav_attrs WHERE run_id = r.id) a ON true
            LEFT JOIN LATERAL (SELECT array_agg(epoch ORDER BY epoch, key) AS epochs,
                                      array_agg(key ORDER BY epoch, key) AS keys,
                                      array_agg(value ORDER BY epoch, key) AS vals
                               FROM eav_metrics WHERE run_id = r.id) m ON true
            WHERE r.id = %s""", (run_id,)).fetchone()
        doc = dict(zip(pg.RUN_COLS, row[:8]))
        doc["_id"] = doc.pop("id")
        flat: dict[str, dict] = {}
        for section, key, vt, vn in zip(*(row[8:12] if row[8] else ([],) * 4)):
            flat.setdefault(section, {})[key] = vn if vn is not None else vt
        for section, kv in flat.items():
            doc[section] = pg.unflatten(kv)
        if row[12]:
            epochs: dict[int, dict] = {}
            for ep, k, v in zip(row[12], row[13], row[14]):
                epochs.setdefault(ep, {"epoch": ep})[k] = v
            doc["metrics"] = [epochs[e] for e in sorted(epochs)]
        return {k: v for k, v in doc.items() if v is not None}

    def eps_filter(self, mx):
        return self._ids("""SELECT run_id FROM eav_attrs WHERE section = 'config'
            AND key IN ('epsilon', 'dp.epsilon') AND value_num <= %s""", (mx,))

    def multi_filter(self):
        return self._ids("""
            SELECT r.id FROM eav_runs r
            JOIN eav_attrs a1 ON a1.run_id = r.id AND a1.section = 'config'
                             AND a1.key = 'optimizer'  AND a1.value_text = %s
            JOIN eav_attrs a2 ON a2.run_id = r.id AND a2.section = 'config'
                             AND a2.key = 'batch_size' AND a2.value_num = %s
            JOIN eav_attrs a3 ON a3.run_id = r.id AND a3.section = 'config'
                             AND a3.key IN ('epsilon', 'dp.epsilon') AND a3.value_num <= %s
            WHERE r.method = %s""",
            (MULTI["optimizer"], MULTI["batch_size"], MULTI["max_eps"], MULTI["method"]))

    def eps_buckets(self):
        return self._buckets(f"""
            WITH t AS (
              SELECT e.value_num AS eps, acc.value_num AS acc
              FROM eav_runs r
              JOIN eav_attrs acc ON acc.run_id = r.id AND acc.section = 'result' AND acc.key = 'best_val_acc'
              LEFT JOIN eav_attrs e ON e.run_id = r.id AND e.section = 'config'
                                   AND e.key IN ('epsilon', 'dp.epsilon')
              WHERE r.method = 'dp_sgd')
            SELECT {BUCKET_CASE} AS b, count(*), avg(acc) FROM t GROUP BY 1""")

    def trajectory(self, run_id):
        return [tuple(r) for r in self.conn.execute("""
            SELECT epoch,
                   max(value) FILTER (WHERE key IN ('train_loss', 'loss')),
                   max(value) FILTER (WHERE key IN ('val_acc', 'acc'))
            FROM eav_metrics WHERE run_id = %s GROUP BY epoch ORDER BY epoch""", (run_id,)).fetchall()]

    def absent_metrics(self):
        return self.conn.execute("""SELECT count(*) FROM eav_runs r
            WHERE NOT EXISTS (SELECT 1 FROM eav_metrics m WHERE m.run_id = r.id)""").fetchone()[0]

    def null_epsilon(self):
        return self.conn.execute("""SELECT count(*) FROM eav_attrs WHERE section = 'config'
            AND key IN ('epsilon', 'dp.epsilon') AND value_num IS NULL AND value_text IS NULL""").fetchone()[0]

    def plan_sql(self, which):
        if which == "eps":
            return ("""SELECT run_id FROM eav_attrs WHERE section = 'config'
                       AND key IN ('epsilon', 'dp.epsilon') AND value_num <= %s""", (1.0,))
        return ("""SELECT r.id FROM eav_runs r
            JOIN eav_attrs a1 ON a1.run_id = r.id AND a1.section = 'config' AND a1.key = 'optimizer' AND a1.value_text = %s
            JOIN eav_attrs a2 ON a2.run_id = r.id AND a2.section = 'config' AND a2.key = 'batch_size' AND a2.value_num = %s
            JOIN eav_attrs a3 ON a3.run_id = r.id AND a3.section = 'config' AND a3.key IN ('epsilon','dp.epsilon') AND a3.value_num <= %s
            WHERE r.method = %s""", (MULTI["optimizer"], MULTI["batch_size"], MULTI["max_eps"], MULTI["method"]))

    def make_run(self, run_id):
        self.conn.execute("""INSERT INTO eav_runs (id, experiment_id, method, status, created_at, schema_version)
            VALUES (%s,'exp_bench','dp_sgd','running','2026-12-01T00:00:00Z',3)""", (run_id,))
        self.conn.execute("INSERT INTO eav_attrs VALUES (%s,'config','lr',NULL,0.01)", (run_id,))

    def append(self, run_id, e):
        self.conn.execute("INSERT INTO eav_metrics VALUES (%s,%s,'train_loss',%s), (%s,%s,'val_acc',%s)",
                          (run_id, e["epoch"], e["train_loss"], run_id, e["epoch"], e["val_acc"]))

    def drop_run(self, run_id):
        self.conn.execute("DELETE FROM eav_runs WHERE id = %s", (run_id,))

    def insert_new_method(self, run_id):
        with self.conn.transaction():
            self.conn.execute("""INSERT INTO eav_runs (id, experiment_id, method, status, created_at, schema_version)
                VALUES (%s,'exp_bench','quantum_annealer','running','2026-12-01T00:00:00Z',3)""", (run_id,))
            for k, v in pg.flatten(NEW_METHOD_CONFIG).items():
                self.conn.execute("INSERT INTO eav_attrs VALUES (%s,'config',%s,%s,%s)", (run_id, k, *pg.typed(v)))
        return False

    def undo_new_method(self, run_id):
        self.drop_run(run_id)


class Wide(PgBase):
    name = "wide"

    def load(self, runs):
        self.cols = pg.load_wide(self.conn, runs)

    def point_read(self, run_id):
        cur = self.conn.execute("""SELECT w.*, (SELECT array_agg(ARRAY[epoch, loss, acc, train_loss, val_acc]
                                    ORDER BY epoch) FROM wide_metrics WHERE run_id = w.id)
                                   FROM wide_runs w WHERE w.id = %s""", (run_id,))
        row = cur.fetchone()
        names = [d.name for d in cur.description]
        doc: dict[str, Any] = {}
        flat: dict[str, dict] = {}
        for name, v in zip(names[:-1], row[:-1]):
            if name in pg.RUN_COLS:
                doc[name] = v
            elif v is not None:  # a NULL cell could be absent or null; no way to tell
                section, _, key = name.partition("__")
                flat.setdefault(section, {})[key.replace("__", ".")] = v
        for section, kv in flat.items():
            doc[section] = pg.unflatten(kv)
        if row[-1]:
            doc["metrics"] = [{"epoch": int(ep), **{k: v for k, v in zip(pg.METRIC_KEYS, vals) if v is not None}}
                              for ep, *vals in row[-1]]
        doc["_id"] = doc.pop("id")
        return {k: v for k, v in doc.items() if v is not None}

    def eps_filter(self, mx):
        return self._ids('SELECT id FROM wide_runs WHERE "config__epsilon" <= %s OR "config__dp__epsilon" <= %s',
                         (mx, mx))

    def multi_filter(self):
        return self._ids("""SELECT id FROM wide_runs WHERE method = %s AND "config__optimizer" = %s
            AND "config__batch_size" = %s AND ("config__epsilon" <= %s OR "config__dp__epsilon" <= %s)""",
                         (MULTI["method"], MULTI["optimizer"], MULTI["batch_size"], MULTI["max_eps"], MULTI["max_eps"]))

    def eps_buckets(self):
        return self._buckets(f"""
            WITH t AS (SELECT COALESCE("config__dp__epsilon", "config__epsilon") AS eps,
                              "result__best_val_acc" AS acc
                       FROM wide_runs WHERE method = 'dp_sgd' AND "result__best_val_acc" IS NOT NULL)
            SELECT {BUCKET_CASE} AS b, count(*), avg(acc) FROM t GROUP BY 1""")

    def trajectory(self, run_id):
        return [tuple(r) for r in self.conn.execute("""SELECT epoch, COALESCE(train_loss, loss),
            COALESCE(val_acc, acc) FROM wide_metrics WHERE run_id = %s ORDER BY epoch""", (run_id,)).fetchall()]

    def absent_metrics(self):
        return self.conn.execute("""SELECT count(*) FROM wide_runs r
            WHERE NOT EXISTS (SELECT 1 FROM wide_metrics m WHERE m.run_id = r.id)""").fetchone()[0]

    def null_epsilon(self):
        # The data cannot distinguish absent from null. This only works because
        # the query encodes outside knowledge: every dp_sgd run carries epsilon.
        return self.conn.execute("""SELECT count(*) FROM wide_runs WHERE method = 'dp_sgd'
            AND "config__epsilon" IS NULL AND "config__dp__epsilon" IS NULL""").fetchone()[0]

    def plan_sql(self, which):
        if which == "eps":
            return 'SELECT id FROM wide_runs WHERE "config__epsilon" <= %s OR "config__dp__epsilon" <= %s', (1.0, 1.0)
        return ("""SELECT id FROM wide_runs WHERE method = %s AND "config__optimizer" = %s
            AND "config__batch_size" = %s AND ("config__epsilon" <= %s OR "config__dp__epsilon" <= %s)""",
                (MULTI["method"], MULTI["optimizer"], MULTI["batch_size"], MULTI["max_eps"], MULTI["max_eps"]))

    def make_run(self, run_id):
        self.conn.execute("""INSERT INTO wide_runs (id, experiment_id, method, status, created_at, schema_version, "config__lr")
            VALUES (%s,'exp_bench','dp_sgd','running','2026-12-01T00:00:00Z',3,0.01)""", (run_id,))

    def append(self, run_id, e):
        self.conn.execute("INSERT INTO wide_metrics (run_id, epoch, train_loss, val_acc) VALUES (%s,%s,%s,%s)",
                          (run_id, e["epoch"], e["train_loss"], e["val_acc"]))

    def drop_run(self, run_id):
        self.conn.execute("DELETE FROM wide_runs WHERE id = %s", (run_id,))

    def insert_new_method(self, run_id):
        flat = pg.flatten(NEW_METHOD_CONFIG)
        self.added = [pg.col_name(f"config.{k}") for k in flat]
        types = ["bigint" if isinstance(v, int) else "float8" if isinstance(v, float) else "text"
                 for v in flat.values()]
        with self.conn.transaction():
            adds = ", ".join(f'ADD COLUMN "{c}" {t}' for c, t in zip(self.added, types))
            self.conn.execute(f"ALTER TABLE wide_runs {adds}")
            cols = ", ".join(f'"{c}"' for c in self.added)
            ph = ", ".join(["%s"] * len(self.added))
            self.conn.execute(f"""INSERT INTO wide_runs (id, experiment_id, method, status, created_at,
                schema_version, {cols}) VALUES (%s,'exp_bench','quantum_annealer','running',
                '2026-12-01T00:00:00Z',3,{ph})""", (run_id, *flat.values()))
        return True  # needed ALTER TABLE

    def undo_new_method(self, run_id):
        self.drop_run(run_id)
        drops = ", ".join(f'DROP COLUMN "{c}"' for c in self.added)
        self.conn.execute(f"ALTER TABLE wide_runs {drops}")


# ---------------------------------------------------------------- timing
def timed(fn: Callable[[], Any], repeat: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 3),
            "p95_ms": round(ts[min(len(ts) - 1, int(0.95 * len(ts)))], 3),
            "repeat": repeat}


def cycling(fn: Callable[[Any], Any], items: list) -> Callable[[], Any]:
    it = iter(items * 1000)
    return lambda: fn(next(it))


def close(a, b, tol=1e-6) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_buckets(got: dict, want: dict) -> bool:
    return set(got) == set(want) and all(got[k][0] == want[k][0] and close(got[k][1], want[k][1]) for k in want)


def same_traj(got: list, want: list) -> bool:
    return len(got) == len(want) and all(
        g[0] == w[0] and close(g[1], w[1]) and close(g[2], w[2]) for g, w in zip(got, want))


def fidelity(doc: dict, truth: dict) -> dict:
    """How faithfully a reconstructed config matches the original document."""
    want, got = pg.flatten(truth["config"]), pg.flatten(doc.get("config", {}))
    missing = [k for k in want if k not in got]
    num = (int, float)
    both_num = lambda a, b: isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) \
        and not isinstance(b, bool)
    int_as_float = [k for k in want if k in got and isinstance(want[k], int) and isinstance(got[k], float)
                    and both_num(got[k], want[k]) and got[k] == want[k]]
    retyped = [k for k in want if k in got and type(got[k]) is not type(want[k]) and k not in int_as_float]
    return {"missing": missing, "retyped": retyped, "int_as_float": int_as_float}


# ------------------------------------------------------------------ main
def bench_size(n: int, seed: int, systems: list[str], reads: int, durability: str = "default") -> dict:
    data = generate(n, seed=seed)
    runs = data["runs"]
    ref = Reference(runs)
    rng = random.Random(seed + 1)
    point_ids = [r["_id"] for r in rng.sample(runs, min(reads, len(runs)))]
    with_metrics = [r for r in runs if r.get("metrics")]
    traj_ids = [r["_id"] for r in rng.sample(with_metrics, min(reads // 2, len(with_metrics)))]

    out: dict[str, Any] = {"runs": n, "seed": seed, "systems": systems, "durability": durability, "load_s": {}, "size_mb": {},
                           "queries": {}, "plans": {}, "fidelity": {}, "writes": {}}

    impls = {}
    conn = None
    if any(s != "mongo" for s in systems):
        pg.ensure_database()
        conn = pg.connect()
        if durability == "relaxed":
            conn.execute("SET synchronous_commit = off")
    for s in systems:
        t = time.perf_counter()
        if s == "mongo":
            impl = Mongo(durability)
            elapsed = impl.load(n, seed)
        else:
            impl = {"jsonb": Jsonb, "eav": Eav, "wide": Wide}[s](conn)
            impl.load(runs)
            elapsed = time.perf_counter() - t
        out["load_s"][s] = round(elapsed, 2)
        impls[s] = impl
        print(f"  loaded {s:6s} in {out['load_s'][s]:.2f}s")

    if conn:
        for k, v in pg.table_sizes(conn).items():
            if k in impls:
                out["size_mb"][k] = round(v / 1_048_576, 2)
        if "wide" in impls:
            out["wide_null_share"] = round(pg.wide_null_share(conn, impls["wide"].cols), 3)
            out["wide_columns"] = len(impls["wide"].cols)
    if "mongo" in impls:
        out["size_mb"]["mongo"] = round(impls["mongo"].size_bytes() / 1_048_576, 2)

    checks = {
        "eps_filter":     (lambda i: i.eps_filter(1.0), ref.eps_filter(1.0), lambda g, w: g == w, 30),
        "multi_filter":   (lambda i: i.multi_filter(), ref.multi_filter(), lambda g, w: g == w, 30),
        "eps_buckets":    (lambda i: i.eps_buckets(), ref.eps_buckets(), same_buckets, 20),
        "absent_metrics": (lambda i: i.absent_metrics(), ref.absent_metrics(), lambda g, w: g == w, 20),
        "null_epsilon":   (lambda i: i.null_epsilon(), ref.null_epsilon(), lambda g, w: g == w, 20),
    }

    for qname, (call, want, ok, rep) in checks.items():
        out["queries"][qname] = {}
        for s, impl in impls.items():
            got = call(impl)
            res = timed(lambda: call(impl), rep)
            res["correct"] = bool(ok(got, want))
            out["queries"][qname][s] = res

    out["queries"]["point_read"] = {}
    out["queries"]["trajectory"] = {}
    for s, impl in impls.items():
        out["queries"]["point_read"][s] = timed(cycling(impl.point_read, point_ids), len(point_ids))
        out["queries"]["point_read"][s]["correct"] = True
        traj_ok = all(same_traj(impl.trajectory(i), ref.trajectory(i)) for i in traj_ids)
        out["queries"]["trajectory"][s] = timed(cycling(impl.trajectory, traj_ids), len(traj_ids))
        out["queries"]["trajectory"][s]["correct"] = traj_ok

        sample = point_ids[:200]
        miss = retyped = i2f = 0
        examples: dict[str, set] = {"missing": set(), "retyped": set(), "int_as_float": set()}
        for rid in sample:
            f = fidelity(impl.point_read(rid), ref.by_id[rid])
            miss += bool(f["missing"])
            retyped += bool(f["retyped"])
            i2f += bool(f["int_as_float"])
            for k in examples:
                examples[k].update(f[k])
        out["fidelity"][s] = {"sampled": len(sample), "runs_with_missing_fields": miss,
                              "runs_with_retyped_fields": retyped, "runs_with_int_as_float": i2f,
                              "example_missing": sorted(examples["missing"])[:6],
                              "example_retyped": sorted(examples["retyped"])[:6],
                              "example_int_as_float": sorted(examples["int_as_float"])[:6]}

    for s, impl in impls.items():
        try:
            out["plans"][s] = {"eps_filter": impl.plan("eps"), "multi_filter": impl.plan("multi")}
        except Exception as exc:  # pragma: no cover
            out["plans"][s] = {"error": str(exc)}

    for s, impl in impls.items():
        rid = f"run_bench_{uuid.uuid4().hex[:8]}"
        impl.make_run(rid)
        times = []
        for ep in range(1, 201):
            e = {"epoch": ep, "train_loss": round(2.0 / ep, 4), "val_acc": round(min(0.95, 0.004 * ep), 4)}
            t = time.perf_counter()
            impl.append(rid, e)
            times.append((time.perf_counter() - t) * 1000)
        impl.drop_run(rid)

        nid = f"run_new_{uuid.uuid4().hex[:8]}"
        t = time.perf_counter()
        schema_change = impl.insert_new_method(nid)
        new_ms = (time.perf_counter() - t) * 1000
        impl.undo_new_method(nid)

        out["writes"][s] = {
            "append_median_ms": round(statistics.median(times), 3),
            "append_first20_median_ms": round(statistics.median(times[:20]), 3),
            "append_last20_median_ms": round(statistics.median(times[-20:]), 3),
            "new_method_insert_ms": round(new_ms, 3),
            "new_method_needs_schema_change": schema_change,
        }

    if conn:
        conn.close()
    return out


def to_markdown(r: dict) -> str:
    sys_ = r["systems"]
    lines = [f"# Benchmark — {r['runs']:,} runs (seed {r['seed']}, durability: {r.get('durability', 'default')})", ""]
    lines += ["## Query latency (median ms; ✗ = wrong answer)", "",
              "| query | " + " | ".join(sys_) + " |", "|---|" + "---|" * len(sys_)]
    for q in ("point_read", "eps_filter", "multi_filter", "eps_buckets", "trajectory",
              "absent_metrics", "null_epsilon"):
        cells = []
        for s in sys_:
            c = r["queries"][q][s]
            cells.append(f"{c['median_ms']:.2f}" + ("" if c["correct"] else " ✗"))
        lines.append(f"| {q} | " + " | ".join(cells) + " |")
    lines += ["", "## Writes", "", "| | " + " | ".join(sys_) + " |", "|---|" + "---|" * len(sys_)]
    for k, label in (("append_first20_median_ms", "append, first 20 epochs (ms)"),
                     ("append_last20_median_ms", "append, last 20 of 200 (ms)"),
                     ("new_method_insert_ms", "insert undeclared method (ms)"),
                     ("new_method_needs_schema_change", "needs schema change")):
        lines.append(f"| {label} | " + " | ".join(str(r["writes"][s][k]) for s in sys_) + " |")
    lines += ["", "## Reconstruction fidelity (point read vs original document)", "",
              "| system | fields lost | type changed (list/bool → string) | int came back as float |",
              "|---|---|---|---|"]
    for s in sys_:
        f = r["fidelity"][s]
        n = f["sampled"]

        def cell(count, ex):
            return f"{count}/{n}" + (f" ({', '.join(ex)})" if ex else "")
        lines.append(f"| {s} | {cell(f['runs_with_missing_fields'], f['example_missing'])} | "
                     f"{cell(f['runs_with_retyped_fields'], f['example_retyped'])} | "
                     f"{cell(f['runs_with_int_as_float'], f['example_int_as_float'])} |")
    lines += ["", "## Storage and load", "", "| system | load (s) | size incl. indexes (MB) |", "|---|---|---|"]
    for s in sys_:
        lines.append(f"| {s} | {r['load_s'][s]} | {r['size_mb'].get(s, '')} |")
    if "wide_null_share" in r:
        lines += ["", f"Wide table: {r['wide_columns']} attribute columns, "
                      f"{100 * r['wide_null_share']:.1f}% of attribute cells NULL."]
    lines += ["", "## Query plans", ""]
    for s in sys_:
        p = r["plans"][s]
        if "error" in p:
            lines.append(f"- **{s}**: {p['error']}")
            continue
        lines.append(f"- **{s}** eps_filter: {' → '.join(p['eps_filter'])}")
        lines.append(f"- **{s}** multi_filter: {' → '.join(p['multi_filter'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MongoDB vs PostgreSQL (JSONB, EAV, wide)")
    ap.add_argument("--sizes", default="10000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--systems", default=",".join(ALL_SYSTEMS))
    ap.add_argument("--reads", type=int, default=200, help="point reads per system")
    ap.add_argument("--durability", choices=("default", "relaxed"), default="default",
                    help="relaxed: Mongo w=1,j=false and Postgres synchronous_commit=off")
    args = ap.parse_args(argv)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    RESULTS_DIR.mkdir(exist_ok=True)
    for n in (int(x) for x in args.sizes.split(",")):
        print(f"\n=== {n:,} runs ===")
        res = bench_size(n, args.seed, systems, args.reads, args.durability)
        tag = f"{n}" if args.durability == "default" else f"{n}_{args.durability}"
        (RESULTS_DIR / f"bench_{tag}.json").write_text(json.dumps(res, indent=2, default=str))
        md = to_markdown(res)
        (RESULTS_DIR / f"bench_{tag}.md").write_text(md)
        print(md)
        bad = [(q, s) for q, d in res["queries"].items() for s, c in d.items() if not c["correct"]]
        if bad:
            print("WRONG ANSWERS:", bad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
