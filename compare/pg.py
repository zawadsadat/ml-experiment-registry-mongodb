"""The same registry, stored three ways in PostgreSQL.

Each design is the relational model doing its honest best with a sparse,
open-ended attribute space:

  jsonb  The document model inside Postgres. Fixed columns for the fields every
         run shares, JSONB for config / metrics / result / environment. A GIN
         index for containment and partial expression indexes on epsilon, one
         per layout, mirroring the two partial indexes on the MongoDB side.
         This is the design the professor asked about, and the strongest of
         the three.

  eav    Entity-attribute-value. One row per (run, section, key). Values are
         typed into value_num / value_text so numeric comparisons stay
         indexable, which is the best version of EAV, not the strawman. The
         schema never changes when a method is added. The price is joins,
         reconstruction, and lost types (an int comes back as a float).

  wide   One column per distinct flattened field across every method. Mostly
         NULL. Adding a method means ALTER TABLE. Cannot tell a field that is
         absent from one that is present with value null.

Nested config is flattened with dots for eav and wide (config.dp.epsilon) and
re-nested in Python on read, because neither design has anywhere else to put it.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable

import psycopg

DSN = os.environ.get("REGISTRY_PG_DSN", "host=localhost dbname=registry")
ADMIN_DSN = os.environ.get("REGISTRY_PG_ADMIN_DSN", "host=localhost dbname=postgres")

RUN_COLS = ["id", "experiment_id", "method", "dataset", "status",
            "created_at", "finished_at", "schema_version"]
SECTIONS = ("config", "result", "environment")
METRIC_KEYS = ("loss", "acc", "train_loss", "val_acc")


def ensure_database(name: str = "registry") -> None:
    """Create the target database if it does not exist yet."""
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{name}"')


def connect() -> psycopg.Connection:
    return psycopg.connect(DSN, autocommit=True)


# ----------------------------------------------------------- flattening
def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """{'dp': {'epsilon': 1}} -> {'dp.epsilon': 1}. Lists stay as leaves."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def unflatten(flat: dict[str, Any]) -> dict:
    out: dict = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out


def typed(v: Any) -> tuple[str | None, float | None]:
    """Split a value into (value_text, value_num) for typed EAV storage."""
    if v is None:
        return None, None
    if isinstance(v, bool):
        return ("true" if v else "false"), None
    if isinstance(v, (int, float)):
        return None, float(v)
    if isinstance(v, str):
        return v, None
    return json.dumps(v), None


def col_name(key: str) -> str:
    """config.dp.epsilon -> config__dp__epsilon (a legal, readable identifier)."""
    return key.replace(".", "__")


def _run_row(r: dict) -> list:
    return [r["_id"], r["experiment_id"], r["method"], r.get("dataset"), r["status"],
            r["created_at"], r.get("finished_at"), r["schema_version"]]


# ---------------------------------------------------------------- JSONB
JSONB_DDL = """
DROP TABLE IF EXISTS runs_jsonb;
CREATE TABLE runs_jsonb (
    id             text PRIMARY KEY,
    experiment_id  text NOT NULL,
    method         text NOT NULL,
    dataset        text,
    status         text NOT NULL,
    created_at     timestamptz NOT NULL,
    finished_at    timestamptz,
    schema_version int NOT NULL,
    config         jsonb NOT NULL,
    metrics        jsonb,
    result         jsonb,
    environment    jsonb
);
"""
JSONB_INDEXES = """
CREATE INDEX jsonb_exp_created ON runs_jsonb (experiment_id, created_at DESC);
CREATE INDEX jsonb_method      ON runs_jsonb (method);
CREATE INDEX jsonb_config_gin  ON runs_jsonb USING gin (config jsonb_path_ops);
CREATE INDEX jsonb_eps_flat    ON runs_jsonb (((config->>'epsilon')::float8))
    WHERE config ? 'epsilon';
CREATE INDEX jsonb_eps_nested  ON runs_jsonb (((config->'dp'->>'epsilon')::float8))
    WHERE config ? 'dp';
ANALYZE runs_jsonb;
"""


def load_jsonb(conn: psycopg.Connection, runs: Iterable[dict]) -> None:
    conn.execute(JSONB_DDL)
    cols = RUN_COLS + ["config", "metrics", "result", "environment"]
    with conn.cursor() as cur:
        with cur.copy(f"COPY runs_jsonb ({', '.join(cols)}) FROM STDIN") as cp:
            for r in runs:
                cp.write_row(_run_row(r) + [
                    json.dumps(r["config"]),
                    json.dumps(r["metrics"]) if "metrics" in r else None,
                    json.dumps(r["result"]) if "result" in r else None,
                    json.dumps(r["environment"]) if "environment" in r else None,
                ])
    conn.execute(JSONB_INDEXES)


# ------------------------------------------------------------------ EAV
EAV_DDL = """
DROP TABLE IF EXISTS eav_metrics, eav_attrs, eav_runs CASCADE;
CREATE TABLE eav_runs (
    id             text PRIMARY KEY,
    experiment_id  text NOT NULL,
    method         text NOT NULL,
    dataset        text,
    status         text NOT NULL,
    created_at     timestamptz NOT NULL,
    finished_at    timestamptz,
    schema_version int NOT NULL
);
CREATE TABLE eav_attrs (
    run_id     text NOT NULL REFERENCES eav_runs(id) ON DELETE CASCADE,
    section    text NOT NULL,          -- config | result | environment
    key        text NOT NULL,          -- flattened, e.g. dp.epsilon
    value_text text,
    value_num  float8,
    PRIMARY KEY (run_id, section, key)
);
CREATE TABLE eav_metrics (
    run_id text NOT NULL REFERENCES eav_runs(id) ON DELETE CASCADE,
    epoch  int  NOT NULL,
    key    text NOT NULL,              -- loss | acc | train_loss | val_acc
    value  float8,
    PRIMARY KEY (run_id, epoch, key)
);
"""
EAV_INDEXES = """
CREATE INDEX eav_runs_exp_created ON eav_runs (experiment_id, created_at DESC);
CREATE INDEX eav_runs_method      ON eav_runs (method);
CREATE INDEX eav_attrs_num        ON eav_attrs (section, key, value_num);
CREATE INDEX eav_attrs_text       ON eav_attrs (section, key, value_text);
ANALYZE eav_runs; ANALYZE eav_attrs; ANALYZE eav_metrics;
"""


def load_eav(conn: psycopg.Connection, runs: list[dict]) -> None:
    conn.execute(EAV_DDL)
    with conn.cursor() as cur:
        with cur.copy(f"COPY eav_runs ({', '.join(RUN_COLS)}) FROM STDIN") as cp:
            for r in runs:
                cp.write_row(_run_row(r))
        with cur.copy("COPY eav_attrs (run_id, section, key, value_text, value_num) FROM STDIN") as cp:
            for r in runs:
                for section in SECTIONS:
                    if section in r:
                        for k, v in flatten(r[section]).items():
                            cp.write_row([r["_id"], section, k, *typed(v)])
        with cur.copy("COPY eav_metrics (run_id, epoch, key, value) FROM STDIN") as cp:
            for r in runs:
                for m in r.get("metrics", []):
                    for k, v in m.items():
                        if k != "epoch":
                            cp.write_row([r["_id"], m["epoch"], k, v])
    conn.execute(EAV_INDEXES)


# ----------------------------------------------------------------- wide
def wide_columns(runs: list[dict]) -> dict[str, str]:
    """Infer one typed column per flattened field across every run.

    That this has to scan the whole dataset to know its schema is the point:
    a wide table must know the entire attribute space in advance.
    """
    seen: dict[str, set[str]] = {}
    for r in runs:
        for section in SECTIONS:
            for k, v in flatten(r.get(section, {})).items():
                key = f"{section}.{k}"
                kinds = seen.setdefault(key, set())
                if v is None:
                    continue
                if isinstance(v, bool):
                    kinds.add("boolean")
                elif isinstance(v, int):
                    kinds.add("bigint")
                elif isinstance(v, float):
                    kinds.add("float8")
                else:
                    kinds.add("text")
    cols: dict[str, str] = {}
    for key in sorted(seen):
        kinds = seen[key]
        if kinds == {"bigint", "float8"}:
            kinds = {"float8"}
        cols[col_name(key)] = kinds.pop() if len(kinds) == 1 else "text"
    return cols


def load_wide(conn: psycopg.Connection, runs: list[dict]) -> dict[str, str]:
    cols = wide_columns(runs)
    col_defs = ",\n    ".join(f'"{c}" {t}' for c, t in cols.items())
    conn.execute(f"""
DROP TABLE IF EXISTS wide_metrics, wide_runs CASCADE;
CREATE TABLE wide_runs (
    id             text PRIMARY KEY,
    experiment_id  text NOT NULL,
    method         text NOT NULL,
    dataset        text,
    status         text NOT NULL,
    created_at     timestamptz NOT NULL,
    finished_at    timestamptz,
    schema_version int NOT NULL,
    {col_defs}
);
CREATE TABLE wide_metrics (
    run_id     text NOT NULL REFERENCES wide_runs(id) ON DELETE CASCADE,
    epoch      int NOT NULL,
    loss       float8,
    acc        float8,
    train_loss float8,
    val_acc    float8,
    PRIMARY KEY (run_id, epoch)
);
""")
    names = list(cols)
    with conn.cursor() as cur:
        quoted = ", ".join(f'"{c}"' for c in names)
        with cur.copy(f"COPY wide_runs ({', '.join(RUN_COLS)}, {quoted}) FROM STDIN") as cp:
            for r in runs:
                flat = {}
                for section in SECTIONS:
                    for k, v in flatten(r.get(section, {})).items():
                        flat[col_name(f"{section}.{k}")] = v
                row = []
                for c in names:
                    v = flat.get(c)
                    if cols[c] == "text" and v is not None and not isinstance(v, str):
                        v = json.dumps(v)
                    row.append(v)
                cp.write_row(_run_row(r) + row)
        with cur.copy("COPY wide_metrics (run_id, epoch, loss, acc, train_loss, val_acc) FROM STDIN") as cp:
            for r in runs:
                for m in r.get("metrics", []):
                    cp.write_row([r["_id"], m["epoch"], m.get("loss"), m.get("acc"),
                                  m.get("train_loss"), m.get("val_acc")])
    conn.execute("""
CREATE INDEX wide_exp_created ON wide_runs (experiment_id, created_at DESC);
CREATE INDEX wide_method      ON wide_runs (method);
CREATE INDEX wide_eps_flat    ON wide_runs ("config__epsilon");
CREATE INDEX wide_eps_nested  ON wide_runs ("config__dp__epsilon");
ANALYZE wide_runs; ANALYZE wide_metrics;
""")
    return cols


def wide_null_share(conn: psycopg.Connection, cols: dict[str, str]) -> float:
    """Fraction of the attribute cells in wide_runs that are NULL."""
    names = list(cols)
    nulls = " + ".join(f'("{c}" IS NULL)::int' for c in names)
    total, null_cells = conn.execute(
        f"SELECT count(*), sum({nulls}) FROM wide_runs").fetchone()
    return float(null_cells) / (total * len(names)) if total else 0.0


def table_sizes(conn: psycopg.Connection) -> dict[str, int]:
    """Total on-disk size per design, tables plus indexes, in bytes."""
    groups = {"jsonb": ["runs_jsonb"],
              "eav": ["eav_runs", "eav_attrs", "eav_metrics"],
              "wide": ["wide_runs", "wide_metrics"]}
    out = {}
    for design, tables in groups.items():
        total = 0
        for t in tables:
            row = conn.execute("SELECT pg_total_relation_size(to_regclass(%s))", (t,)).fetchone()
            total += row[0] or 0
        out[design] = total
    return out
