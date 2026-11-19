"""Severity 1-5 sweep on real frames (data/frames): % flagged at scene and camera level, plus per-rule hit vs clean trip rate.

  python tools/monitor_real_severity.py [--frames data/frames]
  python tools/monitor_real_severity.py --plot-only          # redraw the figure from the saved CSV

Writes results/tables/monitor_real_severity.{csv,md}, monitor_real_severity_rules.csv and
results/figures/monitor_real_severity.png. No threshold is changed. Fixes "off" = defaults, "on" = configs/monitor_fixes.yaml.

Definitions (3 identical cameras, detection consistency 1.0):
  scene level   scene trust < 0.5 (UNTRUSTED)
  camera level  at least one camera-level rule fired (any flag: too_dark, overexposed, blurry, low_contrast,
                dead_camera, glare, haze); the rules fire at any deviation, not only at severe ones
  rule hit rate share of corrupted frames where that rule fired; clean trip rate = share of CLEAN frames where it fired
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_ablation import build_config  # noqa: E402
from monitor_baseline import ROOT, corruptions, health  # noqa: E402
from monitor_frames import load_manifest, to_md  # noqa: E402

CORRS = ["dark", "blur", "fog", "glare"]
SEVS = [1, 2, 3, 4, 5]
RULES = ["too_dark", "overexposed", "blurry", "low_contrast", "dead_camera", "glare", "haze"]
CFGS = {"off": (False, False, False), "on": (True, True, True)}
TABLES = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures" / "monitor_real_severity.png"


def score(img, cfg):
    h = health.camera_health(img, cfg)
    trust, untrusted = health.scene_trust([h.score] * 3, 1.0, cfg)
    return dict(scene=int(untrusted), camera=int(bool(h.flags)), flags=set(h.flags))


def sweep(frames_dir: Path):
    cfgs = {k: build_config(*v) for k, v in CFGS.items()}
    manifest = load_manifest(frames_dir)
    res = {}  # (cfg, corruption|'clean', severity|0) -> list of score dicts
    for m in manifest:
        img = cv2.imread(str(frames_dir / m["filename"]))
        for k, cfg in cfgs.items():
            res.setdefault((k, "clean", 0), []).append(score(img, cfg))
        for c in CORRS:
            for s in SEVS:
                f = corruptions.apply(img, c, s)
                for k, cfg in cfgs.items():
                    res.setdefault((k, c, s), []).append(score(f, cfg))
    return res, len(manifest)


def pct(xs):
    return 100.0 * sum(xs) / len(xs)


def tables(res, n):
    flag_rows, rule_rows = [], []
    for level in ("scene", "camera"):
        for k in CFGS:
            clean = pct([r[level] for r in res[(k, "clean", 0)]])
            for c in CORRS:
                for s in SEVS:
                    flag_rows.append(dict(level=level, fixes=k, corruption=c, severity=s, n_frames=n,
                                          pct_flagged=f"{pct([r[level] for r in res[(k, c, s)]]):.1f}",
                                          clean_pct_flagged=f"{clean:.1f}"))
    for rule in RULES:
        clean = pct([rule in r["flags"] for r in res[("on", "clean", 0)]])
        for c in CORRS:
            for s in SEVS:
                rule_rows.append(dict(rule=rule, corruption=c, severity=s, n_frames=n,
                                      hit_pct=f"{pct([rule in r['flags'] for r in res[('on', c, s)]]):.1f}",
                                      clean_trip_pct=f"{clean:.1f}"))
    return flag_rows, rule_rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_md(flag_rows, rule_rows, n):
    def wide(level, k):
        out = []
        for c in CORRS:
            out.append({"corruption": c, **{f"sev{s}": next(r["pct_flagged"] for r in flag_rows if r["level"] == level
                        and r["fixes"] == k and r["corruption"] == c and r["severity"] == s) for s in SEVS}})
        clean = next(r["clean_pct_flagged"] for r in flag_rows if r["level"] == level and r["fixes"] == k)
        out.append({"corruption": "CLEAN (false alarm)", **{f"sev{s}": clean for s in SEVS}})
        return to_md(out)

    md = [f"nuScenes-mini CAM_FRONT, {n} frames, uncalibrated thresholds, no threshold changes. "
          "Percent of frames flagged; 3 identical cameras, consistency 1.0.\n",
          "Scene level = scene trust < 0.5 (UNTRUSTED). Camera level = at least one camera-level rule fired.\n"]
    for level in ("scene", "camera"):
        for k in CFGS:
            md.append(f"### {level} level, fixes {k}\n\n" + wide(level, k))
    md.append("### Per-rule hit rate vs clean-frame trip rate (fixes on; % of frames)\n")
    md.append("Each pair is (clean trip rate, hit rate) for one rule on one corruption: the x and y of a ROC-style point. "
              "A rule is useful for a corruption when hit is high and clean trip is low. Severity 5 shown; all severities are in "
              "`monitor_real_severity_rules.csv`.\n")
    sev5 = [dict(rule=r["rule"], corruption=r["corruption"], clean_trip_pct=r["clean_trip_pct"], hit_pct=r["hit_pct"])
            for r in rule_rows if r["severity"] == 5 and (float(r["hit_pct"]) > 0 or float(r["clean_trip_pct"]) > 0)]
    md.append(to_md(sev5))
    md.append("Clean-frame trip rate per rule: " + ", ".join(
        f"{rule} {next(r['clean_trip_pct'] for r in rule_rows if r['rule'] == rule)}%" for rule in RULES) + ".\n")
    (TABLES / "monitor_real_severity.md").write_text("\n".join(md))


def plot(flag_rows, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    series = {"dark": "#2a78d6", "blur": "#eb6834", "fog": "#1baf7a", "glare": "#eda100"}  # categorical slots 1-4
    marker = {"dark": "o", "blur": "s", "fog": "^", "glare": "D"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, facecolor=surface)
    for i, level in enumerate(("scene", "camera")):
        for j, k in enumerate(("off", "on")):
            ax = axes[i][j]
            ax.set_facecolor(surface)
            clean = float(next(r["clean_pct_flagged"] for r in flag_rows if r["level"] == level and r["fixes"] == k))
            ax.axhline(clean, color=muted, lw=1.5, ls="--", label="clean frames (false alarm)")
            for c in CORRS:
                ys = [float(next(r["pct_flagged"] for r in flag_rows if r["level"] == level and r["fixes"] == k
                                and r["corruption"] == c and r["severity"] == s)) for s in SEVS]
                ax.plot(SEVS, ys, color=series[c], lw=2, marker=marker[c], ms=6, mec=surface, mew=1.5, label=c)
            lab = "scene level (trust < 0.5)" if level == "scene" else "camera level (any rule fired)"
            ax.set_title(f"{lab}, fixes {'on' if k == 'on' else 'off'}", color=ink, fontsize=11, loc="left")
            ax.set_ylim(-3, 103)
            ax.set_xticks(SEVS)
            ax.grid(axis="y", color=grid, lw=1)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(grid)
            ax.tick_params(colors=muted)
            if j == 0:
                ax.set_ylabel("% of frames flagged", color=muted)
            if i == 1:
                ax.set_xlabel("corruption severity", color=muted)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, labelcolor=ink)
    fig.suptitle(f"Monitor flag rate vs severity, nuScenes-mini CAM_FRONT ({n} frames, uncalibrated)",
                 color=ink, fontsize=13, x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor=surface)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="data/frames")
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()
    if a.plot_only:
        rows = list(csv.DictReader(open(TABLES / "monitor_real_severity.csv")))
        plot(rows, rows[0]["n_frames"])
        return
    res, n = sweep(Path(a.frames))
    flag_rows, rule_rows = tables(res, n)
    write_csv(TABLES / "monitor_real_severity.csv", flag_rows)
    write_csv(TABLES / "monitor_real_severity_rules.csv", rule_rows)
    write_md(flag_rows, rule_rows, n)
    plot(flag_rows, n)
    print("wrote tables and", FIG)


if __name__ == "__main__":
    main()
