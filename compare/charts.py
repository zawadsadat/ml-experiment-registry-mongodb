"""Figures for the report, drawn from results/bench_*.json.

    python -m compare.charts

Writes PNGs to results/figures/. Uses whichever sizes and systems are present.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "figures"

SYSTEMS = ("mongo", "jsonb", "eav", "wide")
LABEL = {"mongo": "MongoDB", "jsonb": "PG JSONB", "eav": "PG EAV", "wide": "PG wide"}
COLOR = {"mongo": "#257de0", "jsonb": "#f47230", "eav": "#00b894", "wide": "#f2a600"}
MARKER = {"mongo": "o", "jsonb": "s", "eav": "^", "wide": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

READS = [("eps_filter", "ε ≤ 1 across both layouts"),
         ("multi_filter", "method + optimizer + batch + ε"),
         ("eps_buckets", "accuracy by ε bucket (aggregate)"),
         ("absent_metrics", "runs with no metrics field")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 10.5, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(tag: str = "") -> dict[int, dict]:
    out = {}
    for p in RESULTS.glob("bench_*.json"):
        m = re.fullmatch(r"bench_(\d+)(_relaxed)?\.json", p.name)
        if m and (m.group(2) or "") == tag:
            out[int(m.group(1))] = json.loads(p.read_text())
    return dict(sorted(out.items()))


def systems_in(runs: dict[int, dict]) -> list[str]:
    present = set().union(*(r["systems"] for r in runs.values()))
    return [s for s in SYSTEMS if s in present]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_read_scaling(runs: dict[int, dict]) -> Path:
    sizes = list(runs)
    sys_ = systems_in(runs)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    for ax, (q, title) in zip(axes.flat, READS):
        for s in sys_:
            ys = [runs[n]["queries"][q][s]["median_ms"] if s in runs[n]["systems"] else None for n in sizes]
            pts = [(n, y) for n, y in zip(sizes, ys) if y is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[s], linewidth=2,
                    marker=MARKER[s], markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=LABEL[s])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes, [f"{n // 1000}k" for n in sizes])
        ax.minorticks_off()
        ax.set_title(title, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("runs in the registry")
    for ax in axes[:, 0]:
        ax.set_ylabel("median latency, ms (log)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(sys_), frameon=False,
               bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / "read_latency_vs_size.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_append(run: dict, durability: str) -> Path:
    sys_ = [s for s in SYSTEMS if s in run["systems"]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.36
    for i, (key, lab, col) in enumerate((("append_first20_median_ms", "epochs 1–20", "#b8b8b8"),
                                         ("append_last20_median_ms", "epochs 181–200", "#4a4a4a"))):
        xs = [j + (i - 0.5) * (w + 0.03) for j in range(len(sys_))]
        ys = [run["writes"][s][key] for s in sys_]
        ax.bar(xs, ys, width=w, color=col, label=lab, edgecolor="white", linewidth=2)
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    ax.set_xticks(range(len(sys_)), [LABEL[s] for s in sys_])
    ax.set_ylabel("median ms per append")
    ax.set_title(f"Appending one epoch to a run ({run['runs']:,} runs, durability: {durability})", loc="left")
    ax.legend(frameon=False, labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    p = OUT / f"append_latency_{durability}.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_storage(run: dict) -> Path:
    sys_ = [s for s in SYSTEMS if s in run["size_mb"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ys = [run["size_mb"][s] for s in sys_]
    ax.bar(range(len(sys_)), ys, width=0.55, color=[COLOR[s] for s in sys_], edgecolor="white", linewidth=2)
    for x, y in enumerate(ys):
        ax.text(x, y, f"{y:.0f} MB", ha="center", va="bottom", fontsize=9, color=TEXT2)
    ax.set_xticks(range(len(sys_)), [LABEL[s] for s in sys_])
    ax.set_ylabel("data + indexes, MB")
    ax.set_title(f"Storage for {run['runs']:,} runs", loc="left")
    style(ax)
    fig.tight_layout()
    p = OUT / "storage.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    default, relaxed = load(), load("_relaxed")
    if not default:
        print("no results/bench_<N>.json found; run python -m compare.bench first")
        return 1
    made = []
    if len(default) > 1:
        made.append(fig_read_scaling(default))
    largest = default[max(default)]
    made.append(fig_storage(largest))
    made.append(fig_append(largest, "default"))
    if relaxed:
        made.append(fig_append(relaxed[max(relaxed)], "relaxed"))
    for p in made:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
