"""Synthetic data generator for the experiment registry.

Produces runs, experiments and artifacts with deliberate heterogeneity:

  * five method families with disjoint configuration fields
  * three coexisting schema versions, with two independent migrations
  * a configurable fraction of runs missing optional fields entirely
  * evaluation-only families that carry no metrics array at all

Runs standalone (no database needed) so the shapes can be inspected:

    python -m registry.generate --runs 20 --out sample.json --seed 1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from typing import Any, Iterator

from registry.families import (
    DATASETS,
    FAMILIES,
    METRIC_FIELDS,
    SCHEMA_VERSIONS,
    TRAINING_FAMILIES,
)

STATUSES = ("completed", "completed", "completed", "failed", "running")

EXPERIMENT_TEMPLATES = [
    ("dp_sweep", "Does tighter DP budget cost accuracy on medical images?", "dp_sgd"),
    ("mia_audit", "How much membership leakage survives DP training?", "mia_shadow"),
    ("backbone_bakeoff", "Which backbone wins per unit of compute?", "vision_backbone"),
    ("fed_noniid", "How badly does non-IID partitioning hurt FedAvg?", "fedavg"),
    ("vpr_descriptors", "Which descriptor holds up as the gallery grows?", "retrieval_eval"),
]


def _iso(ts: dt.datetime) -> str:
    return ts.replace(microsecond=0).isoformat() + "Z"


# Privacy-utility and skew effects, so aggregations over the synthetic data
# show the relationships a real sweep would. Without these, accuracy would be
# independent of every configuration value and every grouped query would come
# back flat, which is unrealistic and makes the demonstration meaningless.
_EPSILON_PENALTY = {0.5: 0.20, 1.0: 0.13, 3.0: 0.07, 8.0: 0.03, None: 0.0}
_ALPHA_PENALTY = {0.1: 0.12, 0.5: 0.05, 10.0: 0.0}


def _accuracy_ceiling(rng: random.Random, family: str, cfg: dict) -> float:
    if family == "dp_sgd":
        eps = cfg["dp"]["epsilon"] if "dp" in cfg else cfg.get("epsilon")
        base = rng.uniform(0.84, 0.92)
        return base - _EPSILON_PENALTY.get(eps, 0.0) + rng.gauss(0, 0.015)
    if family == "fedavg":
        base = rng.uniform(0.80, 0.90)
        return base - _ALPHA_PENALTY.get(cfg.get("non_iid_alpha"), 0.0) + rng.gauss(0, 0.015)
    return rng.uniform(0.62, 0.94)


def _make_metrics(rng: random.Random, family: str, version: int, cfg: dict) -> list[dict]:
    """Per-epoch history, named according to the run's schema version."""
    if family not in TRAINING_FAMILIES:
        return []

    fields = METRIC_FIELDS[version]
    n = cfg.get("epochs") or cfg.get("rounds") or 30
    n = min(int(n), 120)

    ceiling = _accuracy_ceiling(rng, family, cfg)
    loss0 = rng.uniform(1.8, 2.6)
    out = []
    for epoch in range(1, n + 1):
        frac = epoch / n
        acc = ceiling * (1 - pow(2.718, -3.2 * frac)) + rng.gauss(0, 0.012)
        loss = loss0 * pow(2.718, -2.4 * frac) + rng.gauss(0, 0.03)
        out.append(
            {
                "epoch": epoch,
                fields["loss"]: round(max(0.01, loss), 4),
                fields["acc"]: round(min(0.999, max(0.0, acc)), 4),
            }
        )
    return out


def _environment(rng: random.Random) -> dict:
    return {
        "gpu": rng.choice(["V100", "A5000", "RTX3080", "A100"]),
        "commit": "".join(rng.choices("0123456789abcdef", k=7)),
        "seed": rng.choice([0, 1, 42, 1337, 2024]),
        "python": rng.choice(["3.10.14", "3.11.9", "3.12.4"]),
    }


def generate(
    n_runs: int,
    seed: int = 0,
    start: dt.datetime | None = None,
    missing_env_rate: float = 0.18,
    version_weights: tuple[float, float, float] = (0.2, 0.3, 0.5),
) -> dict[str, list[dict]]:
    """Build a complete dataset: experiments, runs, artifacts, method_schemas."""
    rng = random.Random(seed)
    start = start or dt.datetime(2026, 6, 1, 9, 0, 0)

    experiments = []
    for slug, hypothesis, family in EXPERIMENT_TEMPLATES:
        experiments.append(
            {
                "_id": f"exp_{slug}",
                "name": slug.replace("_", " ").title(),
                "hypothesis": hypothesis,
                "primary_family": family,
                "owner": rng.choice(["zawad", "samiha"]),
                "created_at": _iso(start - dt.timedelta(days=rng.randint(30, 120))),
            }
        )

    runs: list[dict] = []
    artifacts: list[dict] = []
    completed_training_ids: list[str] = []

    for i in range(n_runs):
        family = rng.choices(
            list(FAMILIES),
            weights=[0.30, 0.15, 0.25, 0.20, 0.10],
            k=1,
        )[0]
        version = rng.choices(list(SCHEMA_VERSIONS), weights=list(version_weights), k=1)[0]
        builder = FAMILIES[family]
        cfg, build_result = builder(rng, version)

        # Attack runs point at a real target run when one exists.
        if family == "mia_shadow" and completed_training_ids:
            cfg["target_run_id"] = rng.choice(completed_training_ids)
        elif family == "mia_shadow":
            cfg.pop("target_run_id", None)

        exp = next(
            (e for e in experiments if e["primary_family"] == family),
            rng.choice(experiments),
        )

        created = start + dt.timedelta(minutes=17 * i + rng.randint(0, 11))
        status = rng.choices(STATUSES, weights=[0.6, 0.15, 0.1, 0.1, 0.05], k=1)[0]
        metrics = _make_metrics(rng, family, version, cfg)

        if status == "running" and metrics:
            metrics = metrics[: max(1, len(metrics) // 3)]

        run_id = f"run_{i:06d}"
        doc: dict[str, Any] = {
            "_id": run_id,
            "experiment_id": exp["_id"],
            "method": family,
            "dataset": rng.choice(DATASETS),
            "status": status,
            "created_at": _iso(created),
            "schema_version": version,
            "config": cfg,
        }
        if metrics:
            doc["metrics"] = metrics
        if status == "completed":
            doc["result"] = build_result(metrics, version)
            doc["finished_at"] = _iso(created + dt.timedelta(minutes=rng.randint(5, 600)))
        # v1 predates the environment block, and some later runs simply never
        # recorded one. Both are real reasons a field can be absent.
        if version >= 2 and rng.random() > missing_env_rate:
            doc["environment"] = _environment(rng)

        runs.append(doc)
        if family in TRAINING_FAMILIES and status == "completed":
            completed_training_ids.append(run_id)

        for _ in range(rng.choices([0, 1, 2, 5], weights=[0.35, 0.3, 0.25, 0.1], k=1)[0]):
            kind = rng.choice(["checkpoint", "plot", "log", "predictions"])
            artifacts.append(
                {
                    "run_id": run_id,
                    "kind": kind,
                    "path": f"s3://registry/{run_id}/{kind}_{rng.randint(1, 99)}",
                    "size_mb": round(rng.uniform(0.1, 940.0), 2),
                    "created_at": _iso(created + dt.timedelta(minutes=rng.randint(1, 500))),
                }
            )

    method_schemas = []
    for family in FAMILIES:
        for version in SCHEMA_VERSIONS:
            cfg, _ = FAMILIES[family](random.Random(7), version)
            method_schemas.append(
                {
                    "_id": f"{family}_v{version}",
                    "method": family,
                    "schema_version": version,
                    "config_fields": sorted(cfg.keys()),
                    "metric_fields": sorted(METRIC_FIELDS[version].values())
                    if family in TRAINING_FAMILIES
                    else [],
                }
            )

    return {
        "experiments": experiments,
        "runs": runs,
        "artifacts": artifacts,
        "method_schemas": method_schemas,
    }


def iter_runs(n_runs: int, seed: int = 0, chunk: int = 5000) -> Iterator[list[dict]]:
    """Yield runs in chunks, for loading volumes too large to hold at once."""
    produced = 0
    while produced < n_runs:
        size = min(chunk, n_runs - produced)
        data = generate(size, seed=seed + produced)
        for r in data["runs"]:
            r["_id"] = f"run_{produced + int(r['_id'].split('_')[1]):06d}"
        yield data["runs"]
        produced += size


def summarize(data: dict[str, list[dict]]) -> dict:
    runs = data["runs"]
    by_family: dict[str, int] = {}
    by_version: dict[int, int] = {}
    no_metrics = 0
    no_env = 0
    for r in runs:
        by_family[r["method"]] = by_family.get(r["method"], 0) + 1
        by_version[r["schema_version"]] = by_version.get(r["schema_version"], 0) + 1
        if "metrics" not in r:
            no_metrics += 1
        if "environment" not in r:
            no_env += 1
    union: set[str] = set()
    for r in runs:
        union.update(r["config"].keys())
    avg_fields = sum(len(r["config"]) for r in runs) / max(1, len(runs))
    return {
        "runs": len(runs),
        "experiments": len(data["experiments"]),
        "artifacts": len(data["artifacts"]),
        "by_family": by_family,
        "by_schema_version": by_version,
        "runs_without_metrics": no_metrics,
        "runs_without_environment": no_env,
        "distinct_config_fields": len(union),
        "avg_config_fields_per_run": round(avg_fields, 2),
        "sparsity": round(1 - avg_fields / max(1, len(union)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic experiment-registry data")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--summary", action="store_true", help="print a shape summary")
    args = ap.parse_args(argv)

    data = generate(args.runs, seed=args.seed)

    if args.summary or not args.out:
        print(json.dumps(summarize(data), indent=2))

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(data, fh, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
