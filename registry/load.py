"""Load generated data into MongoDB and build the indexes.

    python -m registry.load --runs 10000 --drop
"""

from __future__ import annotations

import argparse
import time

from registry.db import ARTIFACTS, EXPERIMENTS, METHOD_SCHEMAS, RUNS, coll_stats, get_db, ping
from registry.generate import generate, summarize
from registry.indexes import ensure_indexes


def load(runs: int, seed: int = 0, drop: bool = False, batch: int = 2000, quiet: bool = False,
         db_name: str | None = None) -> dict:
    db = get_db(name=db_name)
    info = ping()
    if not quiet:
        print(f"MongoDB {info['version']}  replica_set={info['set_name'] or 'NONE'}")
        if not info["is_replica_set"]:
            print("  warning: not a replica set — change streams will not work")

    if drop:
        for coll in (RUNS, EXPERIMENTS, ARTIFACTS, METHOD_SCHEMAS):
            db[coll].drop()
        if not quiet:
            print("  dropped existing collections")

    t0 = time.perf_counter()
    data = generate(runs, seed=seed)

    db[EXPERIMENTS].insert_many(data["experiments"])
    db[METHOD_SCHEMAS].insert_many(data["method_schemas"])

    docs = data["runs"]
    for i in range(0, len(docs), batch):
        db[RUNS].insert_many(docs[i : i + batch], ordered=False)
        if not quiet and len(docs) > batch:
            print(f"  runs {min(i + batch, len(docs))}/{len(docs)}", end="\r")

    arts = data["artifacts"]
    for i in range(0, len(arts), batch):
        db[ARTIFACTS].insert_many(arts[i : i + batch], ordered=False)

    load_s = time.perf_counter() - t0
    if not quiet:
        print(f"\n  inserted in {load_s:.1f}s")
        print("building indexes")
    t1 = time.perf_counter()
    ensure_indexes(db, verbose=not quiet)
    index_s = time.perf_counter() - t1

    stats = summarize(data)
    stats["load_seconds"] = round(load_s, 2)
    stats["index_seconds"] = round(index_s, 2)
    stats["storage_mb"] = round(coll_stats(db, RUNS)["size"] / 1_048_576, 1)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load the registry into MongoDB")
    ap.add_argument("--runs", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--db", default=None, help="database name (default: registry)")
    args = ap.parse_args(argv)

    import json

    print(json.dumps(load(args.runs, args.seed, args.drop, quiet=args.quiet, db_name=args.db), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
