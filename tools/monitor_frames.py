"""Run the monitor on real camera frames (shared by monitor_baseline / monitor_before_after / monitor_ablation).

Frames come from `data/frames/` (see tools/extract_frames.py). Each frame gets clean + dark/blur/fog/glare at
severity 5. Every frame is treated as 3 identical cameras with detection consistency 1.0, the same convention
as the synthetic runs. Thresholds are never changed or calibrated here. Plain Python + numpy (no pandas).

Per-frame rows are cached to results/tables/monitor_real_frames.csv by `evaluate`.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_ablation import CONFIGS, build_config  # noqa: E402
from monitor_baseline import ROOT, SEVERITY, corruptions, health  # noqa: E402

CORRUPTIONS = ["clean", "dark", "blur", "fog", "glare"]
GROUPS = ["all", "day", "night", "rain"]


def load_manifest(frames_dir: Path) -> list[dict]:
    with open(frames_dir / "manifest.csv") as f:
        return list(csv.DictReader(f))


def evaluate(frames_dir, configs=CONFIGS, limit: int | None = None) -> list[dict]:
    """One row per (frame, corruption, config)."""
    frames_dir = Path(frames_dir)
    cfgs = {name: build_config(*flags) for name, flags in configs.items()}
    rows = []
    for m in load_manifest(frames_dir)[:limit]:
        img = cv2.imread(str(frames_dir / m["filename"]))
        if img is None:
            raise FileNotFoundError(m["filename"])
        for cond in CORRUPTIONS:
            f = img if cond == "clean" else corruptions.apply(img, cond, SEVERITY)
            for name, cfg in cfgs.items():
                h = health.camera_health(f, cfg)
                trust, untrusted = health.scene_trust([h.score] * 3, 1.0, cfg)
                rows.append(dict(filename=m["filename"], scene=m["scene"], tag=m["condition"], corruption=cond,
                                 config=name, camera_health=h.score, scene_trust=trust,
                                 untrusted=int(untrusted), flags="|".join(h.flags)))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Mean/std of camera health and scene trust and % UNTRUSTED per (corruption, config, group)."""
    out = []
    keys = sorted({(r["corruption"], r["config"]) for r in rows},
                  key=lambda k: (CORRUPTIONS.index(k[0]), list(CONFIGS).index(k[1])))
    for cond, cfg in keys:
        for g in GROUPS:
            sel = [r for r in rows if r["corruption"] == cond and r["config"] == cfg and (g == "all" or r["tag"] == g)]
            if not sel:
                continue
            h = np.array([r["camera_health"] for r in sel])
            t = np.array([r["scene_trust"] for r in sel])
            u = np.array([r["untrusted"] for r in sel])
            out.append(dict(corruption=cond, config=cfg, group=g, n_frames=len(sel),
                            camera_health_mean=f"{h.mean():.4f}", camera_health_std=f"{h.std():.4f}",
                            scene_trust_mean=f"{t.mean():.4f}", scene_trust_std=f"{t.std():.4f}",
                            pct_untrusted=f"{100 * u.mean():.1f}"))
    return out


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def to_md(rows: list[dict], cols: list[str] | None = None) -> str:
    cols = cols or list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(md) + "\n"


def run_tool(frames_dir: str, config_names: list[str], stem: str, label: str, limit: int | None = None) -> list[dict]:
    """Evaluate only the named configs, write results/tables/<stem>.{csv,md}, return the summary rows."""
    rows = evaluate(frames_dir, {k: CONFIGS[k] for k in config_names}, limit)
    summ = summarize(rows)
    out = ROOT / "results" / "tables"
    write_csv(out / f"{stem}.csv", summ)
    n = len({r["filename"] for r in rows})
    (out / f"{stem}.md").write_text(
        f"nuScenes-mini CAM_FRONT, {n} frames, severity 5, uncalibrated thresholds. {label}\n\n" + to_md(summ))
    if stem == "monitor_real_ablation":
        write_csv(out / "monitor_real_frames.csv", [{**r, "camera_health": f"{r['camera_health']:.4f}",
                                                     "scene_trust": f"{r['scene_trust']:.4f}"} for r in rows])
    return summ
