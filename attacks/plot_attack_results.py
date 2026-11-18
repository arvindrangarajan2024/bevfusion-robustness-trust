"""Plot fused BEVFusion accuracy vs. camera-attack strength, with LiDAR-only as a flat reference.

  python attacks/plot_attack_results.py \
      --pgd  results/attacks/pgd_sweep.csv \
      --fgsm results/attacks/fgsm_sweep.csv \
      --out  results/attacks

Reads the merged sweep CSVs (columns: modality, attack, eps, mAP, NDS, n_frames).
Writes map_vs_eps.png / .pdf (mAP and NDS side by side) and table.md.
The "camera" rows (fused checkpoint with LiDAR removed) score ~0 mAP even clean, so they
are left out of the figure and reported in the table only.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"pgd": "#2a78d6", "fgsm": "#eb6834", "lidar": "#52514e"}


def read(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["eps"], r["mAP"], r["NDS"] = float(r["eps"]), float(r["mAP"]), float(r["NDS"])
            rows.append(r)
    return rows


def series(rows, modality, attack=None):
    pts = sorted((r["eps"], r) for r in rows
                 if r["modality"] == modality and (attack is None or r["attack"] == attack))
    return [e for e, _ in pts], [r for _, r in pts]


def plot(rows, out):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    eps_ticks = sorted({r["eps"] for r in rows})

    for ax, metric in zip(axes, ["mAP", "NDS"]):
        ax.set_facecolor(SURFACE)
        lid_x, lid = series(rows, "lidar")
        if lid:
            ax.axhline(lid[0][metric], color=COLORS["lidar"], lw=2, ls=(0, (5, 4)), zorder=1)
            ax.annotate(f"LiDAR-only (unaffected) {lid[0][metric]:.2f}", (eps_ticks[-1], lid[0][metric]),
                        xytext=(0, 6), textcoords="offset points", ha="right", va="bottom",
                        color=INK2, fontsize=9)
        for attack, name in [("pgd", "Fused, PGD (10 steps)"), ("fgsm", "Fused, FGSM (1 step)")]:
            x, rs = series(rows, "fused", attack)
            if not rs:
                continue
            y = [r[metric] for r in rs]
            ax.plot(x, y, color=COLORS[attack], lw=2, marker="o", ms=7, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=name)
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
        ax.set_xticks(eps_ticks)
        ax.set_xticklabels([f"{e:g}" for e in eps_ticks])
        ax.set_xlim(-0.4, eps_ticks[-1] + 1.2)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Attack strength ε (pixel levels out of 255)")
        ax.set_title(metric, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0].legend(loc="lower left", frameon=False, fontsize=9, handlelength=1.2)
    fig.suptitle("Camera-only attacks pull fused BEVFusion below LiDAR-only (300 nuScenes val frames)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"map_vs_eps.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def table(rows, out):
    lid = next((r for r in rows if r["modality"] == "lidar"), None)
    lines = ["| Model | Attack | ε | mAP | NDS | mAP vs. LiDAR-only |", "|---|---|---|---|---|---|"]
    order = {"fused": 0, "camera": 1, "lidar": 2}
    seen = set()
    for r in sorted(rows, key=lambda r: (order.get(r["modality"], 9), r["attack"], r["eps"])):
        key = (r["modality"], r["attack"] if r["modality"] != "lidar" else "-", r["eps"])
        if r["modality"] == "lidar":
            if "lidar" in seen:
                continue
            seen.add("lidar")
            key = ("lidar", "none", "-")
        if key in seen:
            continue
        seen.add(key)
        rel = f"{r['mAP'] / lid['mAP']:.0%}" if lid else "-"
        eps = key[2] if isinstance(key[2], str) else f"{r['eps']:g}"
        lines.append(f"| {r['modality']} | {key[1]} | {eps} | {r['mAP']:.3f} | {r['NDS']:.3f} | {rel} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")


def plot_slide(rows, out):
    """Single-panel NDS figure for the slide (slide 7 placeholder: pgd_sweep.png), with direct labels."""
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    eps_ticks = sorted({r["eps"] for r in rows})
    _, lid = series(rows, "lidar")
    if lid:
        y = lid[0]["NDS"]
        ax.axhline(y, color=COLORS["lidar"], lw=2, ls=(0, (5, 4)), zorder=1)
        ax.annotate(f"LiDAR-only (unaffected)  {y:.2f}", (eps_ticks[-1], y), xytext=(0, 7),
                    textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=11)
    lines = [("fused", "pgd", COLORS["pgd"], "Fused · PGD"),
             ("fused", "fgsm", COLORS["fgsm"], "Fused · FGSM"),
             ("camera", "pgd", "#1baf7a", "Camera stand-in*")]
    for modality, attack, color, name in lines:
        x, rs = series(rows, modality, attack)
        if not rs:
            continue
        y = [r["NDS"] for r in rs]
        ax.plot(x, y, color=color, lw=2.5, marker="o", ms=8, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{name}  {y[-1]:.2f}", (x[-1] + 0.3, y[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=11)
    ax.set_xticks(eps_ticks)
    ax.set_xticklabels([f"{e:g}" for e in eps_ticks])
    ax.set_xlim(-0.4, eps_ticks[-1] + 0.4)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("ε  (pixel levels out of 255)")
    ax.set_ylabel("NDS")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "*fused checkpoint with all LiDAR input removed · 300 nuScenes val frames",
             fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.10, right=0.70, bottom=0.21, top=0.96)
    fig.savefig(out / "pgd_sweep.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pgd", required=True)
    p.add_argument("--fgsm", default=None)
    p.add_argument("--out", default="results/attacks")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read(a.pgd) + (read(a.fgsm) if a.fgsm else [])
    plot([r for r in rows if r["modality"] != "camera"], out)
    plot_slide(rows, out)
    table(rows, out)
    print(f"wrote {out/'map_vs_eps.png'}, {out/'map_vs_eps.pdf'}, {out/'pgd_sweep.png'}, {out/'table.md'}")


if __name__ == "__main__":
    main()