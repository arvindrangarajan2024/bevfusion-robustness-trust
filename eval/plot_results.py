"""Plots for the report from the CSVs that the eval/ and attacks/ scripts write.

  python eval/plot_results.py --attacks results/attacks/pgd_sweep.csv \
      --modalities results/modalities/summary.csv --profiling results/profiling/*.csv --out results/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODALITY_ORDER = ["camera", "lidar", "fused"]


def plot_attack_sweep(csv_path: Path, out: Path):
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for metric, ax in zip(["mAP", "NDS"], axes):
        for m in [x for x in MODALITY_ORDER if x in df.modality.unique()]:
            d = df[df.modality == m].sort_values("eps")
            ax.plot(d.eps, d[metric], marker="o", label=m)
        ax.set_xlabel("ε (pixel units, 0–255)")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"{df.attack.iloc[0].upper()} attack strength vs. accuracy")
    fig.savefig(out / f"{csv_path.stem}.png", dpi=200)


def plot_corruptions(csv_path: Path, out: Path):
    df = pd.read_csv(csv_path)
    pivot = df[df.split == df.split.iloc[0]].pivot_table(index="corruption", columns="modality", values="NDS")
    pivot = pivot[[m for m in MODALITY_ORDER if m in pivot.columns]]
    ax = pivot.plot.bar(figsize=(7, 3.5), rot=0)
    ax.set_ylabel("NDS")
    ax.set_title("NDS under natural corruptions")
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "corruptions_nds.png", dpi=200)


def plot_cost_accuracy(profiling: list[Path], modalities_csv: Path, out: Path):
    acc = pd.read_csv(modalities_csv)
    acc = acc[(acc.corruption == "none") & (acc.split == acc.split.iloc[0])].set_index("modality")
    fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    for p in profiling:
        prof = pd.read_csv(p).set_index("modality")
        for m in prof.index.intersection(acc.index):
            ax.scatter(prof.loc[m, "mean_ms"], acc.loc[m, "NDS"], s=60)
            ax.annotate(f"{m} ({p.stem})", (prof.loc[m, "mean_ms"], acc.loc[m, "NDS"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel("NDS")
    ax.set_title("Fusion cost vs. accuracy")
    ax.grid(alpha=0.3)
    fig.savefig(out / "cost_vs_accuracy.png", dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attacks", type=Path, nargs="*", default=[])
    p.add_argument("--modalities", type=Path, default=None)
    p.add_argument("--profiling", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for a in args.attacks:
        plot_attack_sweep(a, args.out)
    if args.modalities:
        plot_corruptions(args.modalities, args.out)
        if args.profiling:
            plot_cost_accuracy(args.profiling, args.modalities, args.out)
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
