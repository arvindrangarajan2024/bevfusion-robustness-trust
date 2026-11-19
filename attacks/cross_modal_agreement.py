"""Cross-modal agreement as a runtime trust signal: does fused-vs-LiDAR disagreement reveal camera attacks?

Prof. Liu's suggestion: compare the fused model's detections with the LiDAR-only model's on the same
frame. Camera attacks cannot reach the LiDAR-only model, so if the fused model is being fooled, the two
should disagree, even when the images still look healthy to the image-quality monitor.

CPU only, no GPU or mmdet3d needed. It reads the per-frame pickles the sweeps already wrote:

  python attacks/cross_modal_agreement.py \
      --results /data/cmpe249-fa26/students/$USER/results \
      --out results/attacks/agreement

It looks under --results for:
  pgd300/lidar_*/frames/lidar_*_eps0.pkl          LiDAR-only reference (clean)
  pgd300/fused_eps*/frames/*.pkl                  PGD, fused (no health)
  pgd300_health/fused_eps*/frames/*.pkl           PGD reruns with health (preferred when present)
  fgsm300_health/fused_eps*/frames/*.pkl          FGSM, fused (with health)

Per frame it computes:
  agreement  F1 overlap between fused and LiDAR-only detections: same class, BEV centres within
             --match-dist metres (the nuScenes matching rule), greedy by score. 1 = identical sets.
  retained   share of the LiDAR-only detections the fused model still finds.
  health     the trust monitor's mean camera health (where it was logged).

Outputs in --out:
  agreement.csv          one row per (attack, eps): mean agreement, retained, detection counts, health
  auroc.csv              how well each signal separates attacked frames from clean frames
                         (1.0 = perfectly, 0.5 = no better than chance)
  agreement_table.md     both tables as Markdown, ready for the README/report
  agreement_vs_eps.png   agreement vs. eps for PGD and FGSM, with camera health for contrast
  frames.csv             every frame's values, for the monitor-validity analysis
"""
from __future__ import annotations

import argparse
import csv
import glob
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="folder holding pgd300/, pgd300_health/, fgsm300_health/")
    p.add_argument("--score-thr", type=float, default=0.3, help="detections counted above this score")
    p.add_argument("--match-dist", type=float, default=2.0, help="BEV centre distance (m) for a match")
    p.add_argument("--out", default="results/attacks/agreement")
    return p.parse_args()


# ----------------------------------------------------------------------------- loading

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def has_health(records):
    return any(r.get("camera_health") is not None for r in records)


def find_runs(root: Path):
    """Return (lidar_records, {(attack, eps): (records, source_folder)})."""
    lidar_files = sorted(glob.glob(str(root / "pgd300" / "lidar_*" / "frames" / "lidar_*eps0.pkl")))
    if not lidar_files:
        raise SystemExit(f"no LiDAR-only frames found under {root}/pgd300/lidar_*/frames/")
    lidar = load(lidar_files[0])

    runs = {}
    patterns = ["pgd300/fused_eps*/frames/*.pkl", "pgd300_health/fused_eps*/frames/*.pkl",
                "fgsm300_health/fused_eps*/frames/*.pkl"]
    for pat in patterns:
        for f in sorted(glob.glob(str(root / pat))):
            recs = load(f)
            if not recs:
                continue
            key = (recs[0]["attack"], float(recs[0]["eps"]))
            prev = runs.get(key)
            # prefer a run that logged camera health
            if prev is None or (has_health(recs) and not has_health(prev[0])):
                runs[key] = (recs, str(Path(f).parent.parent.relative_to(root)))
    return lidar, runs


# ----------------------------------------------------------------------------- metrics

def confident(rec, thr):
    keep = np.asarray(rec["scores"]) > thr
    boxes = np.asarray(rec["boxes_3d"])[keep]
    return boxes[:, :2] if len(boxes) else np.zeros((0, 2)), np.asarray(rec["labels"])[keep], \
        np.asarray(rec["scores"])[keep]


def match_count(xy_a, lab_a, sc_a, xy_b, lab_b, max_dist):
    """Greedy one-to-one matching of set A onto set B: same label, centre distance <= max_dist."""
    used = np.zeros(len(xy_b), bool)
    n = 0
    for i in np.argsort(-sc_a):
        if not len(xy_b):
            break
        d = np.linalg.norm(xy_b - xy_a[i], axis=1)
        d[(lab_b != lab_a[i]) | used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= max_dist:
            used[j] = True
            n += 1
    return n


def frame_metrics(fused_rec, lidar_rec, thr, max_dist):
    fx, fl, fs = confident(fused_rec, thr)
    lx, ll, _ = confident(lidar_rec, thr)
    m = match_count(fx, fl, fs, lx, ll, max_dist)
    nf, nl = len(fx), len(lx)
    agreement = 1.0 if nf + nl == 0 else 2 * m / (nf + nl)
    retained = 1.0 if nl == 0 else m / nl
    h = fused_rec.get("camera_health")
    health = float(np.mean(h)) if h is not None else np.nan
    return dict(agreement=agreement, retained=retained, fused_dets=nf, lidar_dets=nl, health=health)


def auroc(clean_scores, attacked_scores):
    """P(attacked frame looks more suspicious than a clean one); ties count half. Higher score = more suspicious."""
    a, b = np.asarray(attacked_scores, float), np.asarray(clean_scores, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return np.nan
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):                      # average ranks over ties
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    ra = ranks[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


# ----------------------------------------------------------------------------- outputs

def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    eps_all = sorted({r["eps"] for r in rows})
    clean = next((r for r in rows if r["eps"] == 0), None)

    def line(attack):
        rs = sorted([r for r in rows if r["attack"] == attack and r["eps"] > 0], key=lambda r: r["eps"])
        if clean:
            rs = [clean] + rs
        return rs

    for attack, color, name in [("pgd", "#2a78d6", "Agreement · PGD"), ("fgsm", "#eb6834", "Agreement · FGSM")]:
        rs = line(attack)
        if len(rs) < 2:
            continue
        x, y = [r["eps"] for r in rs], [r["agreement"] for r in rs]
        ax.plot(x, y, color=color, lw=2.5, marker="o", ms=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.annotate(f"{name}  {y[-1]:.2f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10.5)

    hs = [r for r in rows if not np.isnan(r["health"])]
    if hs:
        hs = sorted(hs, key=lambda r: r["eps"])
        best = {}
        for r in hs:                          # one health point per eps (they are all ~equal)
            best.setdefault(r["eps"], r["health"])
        x, y = list(best), list(best.values())
        ax.plot(x, y, color=INK2, lw=2, ls=(0, (5, 4)), marker="s", ms=6, zorder=2)
        ax.annotate(f"Camera health  {y[-1]:.2f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10.5, color=INK2)

    ax.set_xticks(eps_all)
    ax.set_xticklabels([f"{e:g}" for e in eps_all])
    ax.set_xlim(-0.4, max(eps_all) + 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Attack strength ε (pixel levels out of 255)")
    ax.set_ylabel("Mean per-frame score")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.68, bottom=0.15, top=0.95)
    fig.savefig(out / "agreement_vs_eps.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)


def main():
    args = parse_args()
    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lidar, runs = find_runs(root)
    lidar_by_tok = {r["sample_token"]: r for r in lidar}
    print(f"LiDAR-only reference: {len(lidar)} frames")
    for (attack, eps), (recs, src) in sorted(runs.items()):
        print(f"  {attack:4s} eps={eps:g}: {len(recs)} frames from {src}  (health: {'yes' if has_health(recs) else 'no'})")

    # clean fused frames: eps 0 from any attack folder, preferring one with health
    clean_keys = [k for k in runs if k[1] == 0]
    if not clean_keys:
        raise SystemExit("no clean (eps 0) fused frames found")
    clean_key = max(clean_keys, key=lambda k: has_health(runs[k][0]))

    per_frame = defaultdict(list)       # (attack, eps) -> list of metric dicts
    frame_rows = []
    for (attack, eps), (recs, src) in runs.items():
        if eps == 0 and (attack, eps) != clean_key:
            continue
        key = ("clean", 0.0) if eps == 0 else (attack, eps)
        missing = 0
        for r in recs:
            ref = lidar_by_tok.get(r["sample_token"])
            if ref is None:
                missing += 1
                continue
            m = frame_metrics(r, ref, args.score_thr, args.match_dist)
            per_frame[key].append(m)
            frame_rows.append(dict(attack=key[0], eps=key[1], sample_token=r["sample_token"], source=src, **m))
        if missing:
            print(f"  warning: {missing} {attack} eps={eps:g} frames had no LiDAR-only match (different frame set?)")

    # summary per (attack, eps); the clean row is shared by both attacks
    rows = []
    for (attack, eps), ms in sorted(per_frame.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append(dict(attack=attack, eps=eps, n_frames=len(ms),
                         agreement=float(np.mean([m["agreement"] for m in ms])),
                         retained=float(np.mean([m["retained"] for m in ms])),
                         fused_dets=float(np.mean([m["fused_dets"] for m in ms])),
                         lidar_dets=float(np.mean([m["lidar_dets"] for m in ms])),
                         health=float(np.nanmean([m["health"] for m in ms]))
                         if any(not np.isnan(m["health"]) for m in ms) else np.nan))

    clean_ms = per_frame[("clean", 0.0)]
    au = []
    for (attack, eps), ms in sorted(per_frame.items()):
        if attack == "clean":
            continue
        au.append(dict(attack=attack, eps=eps, signal="cross-modal agreement",
                       auroc=auroc([1 - m["agreement"] for m in clean_ms], [1 - m["agreement"] for m in ms]),
                       n_clean=len(clean_ms), n_attacked=len(ms)))
        if any(not np.isnan(m["health"]) for m in ms) and any(not np.isnan(m["health"]) for m in clean_ms):
            au.append(dict(attack=attack, eps=eps, signal="camera health",
                           auroc=auroc([1 - m["health"] for m in clean_ms], [1 - m["health"] for m in ms]),
                           n_clean=len(clean_ms), n_attacked=len(ms)))

    def write_csv(path, items):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)

    write_csv(out / "agreement.csv", rows)
    write_csv(out / "auroc.csv", au)
    write_csv(out / "frames.csv", frame_rows)

    fmt = lambda v: "-" if isinstance(v, float) and np.isnan(v) else f"{v:.2f}"
    md = ["**Cross-modal agreement (fused vs. LiDAR-only)**", "",
          "| Attack | ε | Frames | Agreement | LiDAR objects retained | Fused dets | LiDAR dets | Camera health |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['attack']} | {r['eps']:g} | {r['n_frames']} | {fmt(r['agreement'])} | {fmt(r['retained'])} "
                  f"| {r['fused_dets']:.1f} | {r['lidar_dets']:.1f} | {fmt(r['health'])} |")
    md += ["", "**Detecting attacked frames (AUROC: 1.0 perfect, 0.5 chance)**", "",
           "| Attack | ε | Signal | AUROC |", "|---|---|---|---|"]
    for a in au:
        md.append(f"| {a['attack']} | {a['eps']:g} | {a['signal']} | {fmt(a['auroc'])} |")
    (out / "agreement_table.md").write_text("\n".join(md) + "\n")
    plot(rows, out)

    print("\n" + "\n".join(md))
    print(f"\nwrote {out}/agreement.csv, auroc.csv, frames.csv, agreement_table.md, agreement_vs_eps.png")


if __name__ == "__main__":
    main()
