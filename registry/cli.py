"""Command-line interface to the experiment registry.

This is what drives the demonstration. Every read command maps to one of the
ten access patterns in queries.py; the write commands show the three write
patterns (insert at launch, append per epoch, close at completion) plus delete.

    python -m registry.cli --help
    python -m registry.cli summary
    python -m registry.cli versions
    python -m registry.cli eps-sweep
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import time
import uuid
from typing import Any

from registry import queries as Q
from registry.db import ARTIFACTS, RUNS, get_db, ping
from registry.indexes import drop_toggleable, ensure_indexes, index_sizes

try:
    from tabulate import tabulate
except ImportError:  # pragma: no cover
    tabulate = None


# ----------------------------------------------------------------- output
def _table(rows: list[dict], headers: list[str] | None = None) -> None:
    if not rows:
        print("  (no results)")
        return
    headers = headers or list(rows[0].keys())
    data = [[_fmt(r.get(h)) for h in headers] for r in rows]
    if tabulate:
        print(tabulate(data, headers=headers, tablefmt="simple"))
    else:
        print("  ".join(headers))
        for row in data:
            print("  ".join(str(c) for c in row))


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, (dict, list)):
        s = json.dumps(v, default=str)
        return s if len(s) <= 60 else s[:57] + "..."
    return "" if v is None else v


def _json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _parse_value(raw: str) -> Any:
    """Interpret a command-line value as JSON if it parses, else as a string."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0, tzinfo=None).isoformat() + "Z"


def _header(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


# ----------------------------------------------------------------- reads
def cmd_ping(db, args):
    _json(ping())


def cmd_summary(db, args):
    _header("Collection sizes")
    _table([{"collection": c, "documents": db[c].estimated_document_count()}
            for c in (RUNS, "experiments", ARTIFACTS, "method_schemas")])

    _header("Runs by method family")
    rows = list(db[RUNS].aggregate([
        {"$group": {"_id": "$method", "runs": {"$sum": 1}}}, {"$sort": {"runs": -1}}]))
    _table([{"method": r["_id"], "runs": r["runs"]} for r in rows])

    _header("Configuration sparsity (computed in the database)")
    _json(Q.run_sparsity(db))


def cmd_show(db, args):
    doc = Q.run_q1(db, args.run_id)
    if not doc:
        print(f"no run {args.run_id}")
        return
    m = doc.get("metrics")
    if m and not args.full and len(m) > 4:
        doc["metrics"] = m[:2] + [f"... {len(m) - 4} more epochs ..."] + m[-2:]
    _json(doc)


def cmd_list(db, args):
    rows = Q.run_q2(db, args.experiment, args.status, limit=args.limit)
    _table([{"run": r["_id"], "method": r["method"], "status": r["status"],
             "v": r["schema_version"], "created": r["created_at"], "dataset": r["dataset"]}
            for r in rows])


def cmd_find_eps(db, args):
    filt = Q.build_q3_epsilon(args.max)
    # Sorted by _id for display only: an unsorted $or returns one index's
    # results before the other's, so the first rows would all share a layout.
    rows = list(db[RUNS].find(filt, {"metrics": 0}).sort("_id", 1).limit(args.limit))
    out = []
    for r in rows:
        c = r["config"]
        eps = c["dp"]["epsilon"] if "dp" in c else c.get("epsilon")
        layout = "nested (v3)" if "dp" in c else "flat (v1/v2)"
        out.append({"run": r["_id"], "v": r["schema_version"], "epsilon": eps,
                    "layout": layout, "status": r["status"]})
    _table(out)
    total = db[RUNS].count_documents(filt)
    parts = []
    for branch in filt["$or"]:
        path = next(iter(branch))
        label = "nested (v3)" if ".dp." in path else "flat (v1/v2)"
        parts.append(f"{db[RUNS].count_documents(branch)} {label}")
    print(f"\n  {total} runs with epsilon <= {args.max} from one query: {', '.join(parts)}")


def cmd_find(db, args):
    value = _parse_value(args.value)
    filt = Q.build_q3_nested(args.path, value)
    rows = list(db[RUNS].find(filt, {"metrics": 0}).limit(args.limit))
    _table([{"run": r["_id"], "method": r["method"], "v": r["schema_version"],
             "status": r["status"], "config": r["config"]} for r in rows])
    print(f"\n  {db[RUNS].count_documents(filt)} runs where {args.path} = {json.dumps(value)}")


def cmd_best(db, args):
    _table([{"method": r["_id"], "best_run": r["best_run"], "best": r["best_value"],
             "dataset": r["dataset"], "considered": r["runs_considered"]}
            for r in Q.run_q4(db, args.metric)])


def cmd_trajectory(db, args):
    out = Q.run_q5(db, args.run_id, args.last)
    if not out:
        print(f"no run {args.run_id}")
        return
    print(f"  {out['_id']}  method={out['method']}  schema v{out['schema_version']}  "
          f"epochs recorded={out['epochs_recorded']}")
    print("  (field names normalised at read time; nothing on disk was rewritten)\n")
    _table(out["trajectory"], ["epoch", "loss", "acc"])


def cmd_group(db, args):
    _table([{args.path: r["_id"], "n": r["n"], "mean": r["mean"], "stddev": r["stddev"],
             "best": r["best"], "worst": r["worst"]}
            for r in Q.run_q6(db, args.path, args.metric)])


def cmd_eps_sweep(db, args):
    print("  dp_sgd accuracy by privacy budget, spanning flat and nested layouts\n")
    _table([{"epsilon_bucket": r["_id"], "runs": r["n"], "mean_acc": r["mean_acc"],
             "stddev": r["stddev_acc"]} for r in Q.run_q6_epsilon_buckets(db)])


def cmd_missing(db, args):
    filt = Q.build_q7_absent(args.path)
    total = db[RUNS].count_documents(filt)
    rows = list(db[RUNS].find(filt, {"metrics": 0}).limit(args.limit))
    _table([{"run": r["_id"], "method": r["method"], "v": r["schema_version"],
             "status": r["status"]} for r in rows])
    print(f"\n  {total} runs have no {args.path} field at all")


def cmd_census(db, args):
    res = Q.run_q7_census(db, args.paths)
    total = res.pop("total", 0)
    _table([{"field": path, "present_in": res.get(path.replace(".", "_"), 0),
             "share": f"{100 * res.get(path.replace('.', '_'), 0) / total:.1f}%" if total else ""}
            for path in args.paths])
    print(f"\n  out of {total} runs")


def cmd_status(db, args):
    _table([{"experiment": r["_id"]["experiment"], "status": r["_id"]["status"], "runs": r["n"]}
            for r in Q.run_q8(db, args.experiment)])


def cmd_artifacts(db, args):
    _table([{"kind": a["kind"], "path": a["path"], "size_mb": a["size_mb"],
             "created": a["created_at"]} for a in Q.run_q9(db, args.run_id)])


def cmd_versions(db, args):
    print("  Three schema versions coexisting in one collection, no migration\n")
    _table(Q.run_q10(db), ["_id", "runs", "old_metric_names", "new_metric_names",
                          "dp_flat", "dp_nested", "dp_null_epsilon", "with_environment"])


def cmd_explain(db, args):
    if args.kind == "eps":
        filt = Q.build_q3_epsilon(float(args.value))
    else:
        filt = Q.build_q3_nested(args.kind, _parse_value(args.value))
    _json(Q.explain_find(db, filt))


def cmd_indexes(db, args):
    if args.action == "drop":
        print("  dropped:", drop_toggleable(db) or "(none present)")
    elif args.action == "build":
        ensure_indexes(db)
    sizes = index_sizes(db)
    _table([{"index": k, "size_kb": round(v / 1024, 1)} for k, v in sorted(sizes.items())])


# ----------------------------------------------------------------- writes
def cmd_new_run(db, args):
    run_id = args.id or f"run_{uuid.uuid4().hex[:8]}"
    doc = {
        "_id": run_id,
        "experiment_id": args.experiment,
        "method": args.method,
        "dataset": args.dataset,
        "status": "running",
        "created_at": _now(),
        "schema_version": args.schema_version,
        "config": json.loads(args.config),
    }
    Q.insert_run(db, doc)
    print(f"  inserted {run_id}  (method '{args.method}' needed no schema change)")
    _json(doc)


def cmd_log(db, args):
    entry = {"epoch": args.epoch, "train_loss": args.loss, "val_acc": args.acc}
    n = Q.append_metric(db, args.run_id, entry)
    print(f"  appended epoch {args.epoch} to {args.run_id}" if n else f"  no run {args.run_id}")


def cmd_finish(db, args):
    n = Q.finish_run(db, args.run_id, json.loads(args.result), _now())
    print(f"  closed {args.run_id}" if n else f"  no run {args.run_id}")


def cmd_delete(db, args):
    _json(Q.delete_run(db, args.run_id))


def cmd_simulate(db, args):
    """Push epochs into a run one at a time, as a training script would."""
    rng = random.Random()
    if not db[RUNS].find_one({"_id": args.run_id}, {"_id": 1}):
        print(f"no run {args.run_id}")
        return
    acc, loss = 0.05, 2.3
    for epoch in range(1, args.epochs + 1):
        acc = min(0.95, acc + (0.9 - acc) * 0.18 + rng.gauss(0, 0.01))
        loss = max(0.05, loss * 0.88 + rng.gauss(0, 0.02))
        Q.append_metric(db, args.run_id, {"epoch": epoch, "train_loss": round(loss, 4),
                                          "val_acc": round(acc, 4)})
        print(f"  epoch {epoch:3d}  loss={loss:.4f}  acc={acc:.4f}")
        time.sleep(args.delay)
    Q.finish_run(db, args.run_id, {"best_val_acc": round(acc, 4)}, _now())
    print(f"  closed {args.run_id}")


def cmd_watch(db, args):
    """Follow changes to the runs collection live, via a change stream."""
    print("  watching runs (Ctrl-C to stop) ...\n")
    try:
        with db[RUNS].watch(full_document="updateLookup") as stream:
            for ch in stream:
                op = ch["operationType"]
                rid = ch.get("documentKey", {}).get("_id")
                if op == "insert":
                    d = ch["fullDocument"]
                    print(f"  INSERT  {rid}  method={d.get('method')}  status={d.get('status')}")
                elif op == "update":
                    fields = list(ch["updateDescription"]["updatedFields"].keys())
                    shown = ", ".join(fields[:3]) + (" ..." if len(fields) > 3 else "")
                    status = (ch.get("fullDocument") or {}).get("status")
                    print(f"  UPDATE  {rid}  [{shown}]  status={status}")
                elif op == "delete":
                    print(f"  DELETE  {rid}")
                else:
                    print(f"  {op.upper()}  {rid}")
    except KeyboardInterrupt:
        print("\n  stopped")


# ------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="registry", description="Experiment registry CLI")
    ap.add_argument("--db", default=None, help="database name (default: registry)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    add("ping", cmd_ping, "server version and replica-set status")
    add("summary", cmd_summary, "collection sizes, families, sparsity")

    p = add("show", cmd_show, "Q1  fetch one run whole")
    p.add_argument("run_id"); p.add_argument("--full", action="store_true")

    p = add("list", cmd_list, "Q2  runs in an experiment, newest first")
    p.add_argument("experiment"); p.add_argument("--status"); p.add_argument("--limit", type=int, default=15)

    p = add("find-eps", cmd_find_eps, "Q3  runs with privacy budget <= MAX (both layouts)")
    p.add_argument("max", type=float); p.add_argument("--limit", type=int, default=10)

    p = add("find", cmd_find, "Q3  runs where a nested field equals a value")
    p.add_argument("path"); p.add_argument("value"); p.add_argument("--limit", type=int, default=10)

    p = add("best", cmd_best, "Q4  best run per method")
    p.add_argument("--metric", default="result.best_val_acc")

    p = add("trajectory", cmd_trajectory, "Q5  metric history, normalised across versions")
    p.add_argument("run_id"); p.add_argument("--last", type=int)

    p = add("group", cmd_group, "Q6  group by a config value, aggregate a metric")
    p.add_argument("path"); p.add_argument("--metric", default="result.best_val_acc")

    add("eps-sweep", cmd_eps_sweep, "Q6  accuracy by privacy budget")

    p = add("missing", cmd_missing, "Q7  runs where a field is absent")
    p.add_argument("path"); p.add_argument("--limit", type=int, default=10)

    p = add("census", cmd_census, "Q7  how many runs carry each field")
    p.add_argument("paths", nargs="+")

    p = add("status", cmd_status, "Q8  run counts by status")
    p.add_argument("experiment", nargs="?")

    p = add("artifacts", cmd_artifacts, "Q9  artifacts for a run")
    p.add_argument("run_id")

    add("versions", cmd_versions, "Q10 schema-version census")

    p = add("explain", cmd_explain, "query plan: 'eps 1.0' or 'config.path value'")
    p.add_argument("kind"); p.add_argument("value")

    p = add("indexes", cmd_indexes, "list index sizes, or drop/build the toggleable ones")
    p.add_argument("action", choices=["list", "drop", "build"], nargs="?", default="list")

    p = add("new-run", cmd_new_run, "insert a run (any config shape)")
    p.add_argument("--method", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--config", required=True, help="JSON object")
    p.add_argument("--dataset", default="unspecified")
    p.add_argument("--schema-version", type=int, default=3)
    p.add_argument("--id")

    p = add("log", cmd_log, "append one epoch ($push)")
    p.add_argument("run_id"); p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--loss", type=float, required=True); p.add_argument("--acc", type=float, required=True)

    p = add("finish", cmd_finish, "close a run with its result")
    p.add_argument("run_id"); p.add_argument("--result", required=True, help="JSON object")

    p = add("delete", cmd_delete, "delete a run and its artifacts")
    p.add_argument("run_id")

    p = add("simulate", cmd_simulate, "stream epochs into a run, then close it")
    p.add_argument("run_id"); p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--delay", type=float, default=0.6)

    add("watch", cmd_watch, "follow live changes via a change stream")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    db = get_db(name=args.db)
    args.fn(db, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
