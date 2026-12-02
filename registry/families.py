"""Method families and schema versions.

This module is the heart of the project's argument. Each family declares a
configuration space that has almost nothing in common with the others, which is
what makes the attribute space *sparse* (any one run fills a small fraction of
the union) and *open-ended* (adding a family adds fields nobody declared).

Three schema versions coexist in the same collection. Two independent
migrations happen between them, so cross-version queries have to cope with
both:

  v1 -> v2 : metric fields renamed.  {epoch, loss, acc} -> {epoch, train_loss, val_acc}
  v2 -> v3 : DP parameters moved.    config.noise_multiplier -> config.dp.noise_multiplier

Nothing is ever rewritten in place. Old runs keep the shape they were written
with, and the query layer is responsible for spanning them.
"""

from __future__ import annotations

import random
from typing import Any, Callable

SCHEMA_VERSIONS = (1, 2, 3)

# Metric field names by schema version. v1 used short names; v2 renamed them.
METRIC_FIELDS: dict[int, dict[str, str]] = {
    1: {"loss": "loss", "acc": "acc"},
    2: {"loss": "train_loss", "acc": "val_acc"},
    3: {"loss": "train_loss", "acc": "val_acc"},
}

DATASETS = [
    "chestxray",
    "isic-skin",
    "mimic-tab",
    "pitts30k",
    "cifar100",
]


def _round(x: float, n: int = 4) -> float:
    return float(round(x, n))


# --------------------------------------------------------------------------
# Family definitions
#
# Each builder returns (config, result_builder). The result builder is called
# once the metric history exists, so the final result can be consistent with
# the trajectory rather than independently random.
# --------------------------------------------------------------------------


def _dp_sgd(rng: random.Random, version: int) -> tuple[dict, Callable]:
    noise = rng.choice([0.5, 0.8, 1.1, 1.5, 2.0])
    clip = rng.choice([0.5, 1.0, 2.0])
    epsilon = rng.choice([0.5, 1.0, 3.0, 8.0, float("inf")])
    dp_params = {
        "noise_multiplier": noise,
        "clip_norm": clip,
        "epsilon": epsilon if epsilon != float("inf") else None,
        "delta": 1e-5,
    }
    cfg: dict[str, Any] = {
        "optimizer": rng.choice(["sgd", "adam"]),
        "lr": rng.choice([0.001, 0.01, 0.05]),
        "batch_size": rng.choice([32, 64, 128]),
        "epochs": rng.choice([30, 50, 80]),
    }
    if version >= 3:
        # v3 nests the DP block.
        cfg["dp"] = dp_params
    else:
        # v1 and v2 kept the DP parameters flat on config.
        cfg.update(dp_params)

    def build_result(metrics: list[dict], ver: int) -> dict:
        acc_key = METRIC_FIELDS[ver]["acc"]
        best = max((m[acc_key] for m in metrics), default=0.0)
        return {
            "best_val_acc": _round(best),
            "final_epsilon": dp_params["epsilon"],
            "epochs_to_best": next(
                (m["epoch"] for m in metrics if m[acc_key] == best), len(metrics)
            ),
        }

    return cfg, build_result


def _mia_shadow(rng: random.Random, version: int) -> tuple[dict, Callable]:
    cfg = {
        "shadow_models": rng.choice([4, 8, 16, 32]),
        "attack_classifier": rng.choice(["logreg", "mlp", "gbdt"]),
        "threshold_rule": rng.choice(["global", "per_class", "per_example"]),
        "feature_set": rng.choice([["loss"], ["loss", "entropy"], ["logits"]]),
        "target_run_id": None,  # wired up by the generator where possible
    }

    def build_result(metrics: list[dict], ver: int) -> dict:
        auc = _round(rng.uniform(0.50, 0.78))
        return {
            "attack_auc": auc,
            "tpr_at_low_fpr": _round(max(0.0, (auc - 0.5) * rng.uniform(0.1, 0.4))),
            "advantage": _round((auc - 0.5) * 2),
        }

    return cfg, build_result


def _vision_backbone(rng: random.Random, version: int) -> tuple[dict, Callable]:
    cfg = {
        "backbone": rng.choice(["resnet50", "vit-b16", "convnext-t", "efficientnet-b0"]),
        "image_size": rng.choice([224, 256, 384]),
        "augment": {
            "policy": rng.choice(["randaug", "autoaug", "none"]),
            "magnitude": rng.choice([5, 9, 15]),
        },
        "optimizer": rng.choice(["sgd", "adamw"]),
        "lr": rng.choice([0.0003, 0.001, 0.01]),
        "epochs": rng.choice([50, 90]),
    }

    def build_result(metrics: list[dict], ver: int) -> dict:
        acc_key = METRIC_FIELDS[ver]["acc"]
        best = max((m[acc_key] for m in metrics), default=0.0)
        return {
            "top1": _round(best),
            "top5": _round(min(0.999, best + rng.uniform(0.05, 0.15))),
            "params_m": rng.choice([5.3, 25.6, 28.6, 86.6]),
        }

    return cfg, build_result


def _fedavg(rng: random.Random, version: int) -> tuple[dict, Callable]:
    cfg = {
        "clients": rng.choice([10, 50, 100]),
        "rounds": rng.choice([50, 100, 200]),
        "participation_rate": rng.choice([0.1, 0.3, 1.0]),
        "local_epochs": rng.choice([1, 2, 5]),
        "aggregation": rng.choice(["fedavg", "fedprox", "scaffold"]),
        "non_iid_alpha": rng.choice([0.1, 0.5, 10.0]),
    }

    def build_result(metrics: list[dict], ver: int) -> dict:
        acc_key = METRIC_FIELDS[ver]["acc"]
        best = max((m[acc_key] for m in metrics), default=0.0)
        return {
            "best_round_acc": _round(best),
            "rounds_to_target": rng.randint(10, cfg["rounds"]),
            "straggler_rate": _round(rng.uniform(0.0, 0.25)),
        }

    return cfg, build_result


def _retrieval_eval(rng: random.Random, version: int) -> tuple[dict, Callable]:
    # An evaluation-only family: no training loop, so no metric history at all.
    # This is the family that makes "find runs where a field is absent" real.
    cfg = {
        "dataset_split": rng.choice(["val", "test"]),
        "gallery_size": rng.choice([1000, 10000, 30000]),
        "descriptor": rng.choice(["netvlad", "cosplace", "mixvpr", "eigenplaces"]),
        "topk": rng.choice([1, 5, 10]),
        "rerank": {
            "enabled": rng.random() < 0.5,
            "method": rng.choice(["geometric", "none"]),
        },
    }

    def build_result(metrics: list[dict], ver: int) -> dict:
        r1 = _round(rng.uniform(0.45, 0.92))
        return {
            "recall_at_1": r1,
            "recall_at_5": _round(min(0.999, r1 + rng.uniform(0.03, 0.09))),
            "map": _round(r1 * rng.uniform(0.85, 0.98)),
        }

    return cfg, build_result


FAMILIES: dict[str, Callable[[random.Random, int], tuple[dict, Callable]]] = {
    "dp_sgd": _dp_sgd,
    "mia_shadow": _mia_shadow,
    "vision_backbone": _vision_backbone,
    "fedavg": _fedavg,
    "retrieval_eval": _retrieval_eval,
}

# Families that produce a per-epoch metric history. retrieval_eval and
# mia_shadow are one-shot evaluations, so their runs carry no metrics array —
# which is exactly the sparseness the document model is supposed to absorb.
TRAINING_FAMILIES = {"dp_sgd", "vision_backbone", "fedavg"}


def config_field_union() -> set[str]:
    """Every top-level config key any family can emit.

    Used by the Postgres wide-table comparison, which needs the union up front.
    That it has to be computed at all is the point: a relational schema must
    know the whole space in advance, and this set grows whenever a family is
    added.
    """
    rng = random.Random(0)
    keys: set[str] = set()
    for name, builder in FAMILIES.items():
        for version in SCHEMA_VERSIONS:
            cfg, _ = builder(rng, version)
            keys.update(cfg.keys())
    return keys
