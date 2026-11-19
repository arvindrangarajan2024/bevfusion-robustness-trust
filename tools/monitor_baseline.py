"""Reproduce the slide-8 monitor numbers on the synthetic frame (CPU only, no ROS, no data).

  python tools/monitor_baseline.py [--config configs/monitor.yaml] [--out results/tables/monitor_baseline.csv]

The frame is the same synthetic one the unit tests use (gradient + checkerboard + noise, seed 0).
Each condition is severity 5. The scene columns use a 3-camera setup (CAM_FRONT_LEFT, CAM_FRONT,
CAM_FRONT_RIGHT) with detection consistency fixed at 1.0. For every condition all three cameras see the
same corrupted frame, except `1_cam_dead`, where one camera is black and two are clean.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
for pkg in ("fault_injector", "trust_monitor"):
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / pkg))
from fault_injector import corruptions  # noqa: E402
from trust_monitor import health  # noqa: E402

CONDITIONS = ["clean", "dark", "blur", "fog", "glare", "1_cam_dead"]
SEVERITY = 5


def synthetic_frame(seed: int = 0, h: int = 450, w: int = 800) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (xx / w * 120 + 60).astype(np.float32)
    checker = (((yy // 25) + (xx // 25)) % 2) * 60
    grey = np.clip(base + checker + rng.normal(0, 5, (h, w)), 0, 255).astype(np.uint8)
    return np.stack([grey] * 3, axis=-1)


def run(cfg: dict | None, consistency: float = 1.0) -> list[dict]:
    img = synthetic_frame()
    rows = []
    for cond in CONDITIONS:
        if cond == "1_cam_dead":
            frames = [corruptions.drop(img), img, img]
        else:
            f = img if cond == "clean" else corruptions.apply(img, cond, SEVERITY)
            frames = [f, f, f]
        hs = [health.camera_health(f, cfg) for f in frames]
        trust, untrusted = health.scene_trust([h.score for h in hs], consistency, cfg)
        rows.append(dict(
            condition=cond, severity="" if cond == "clean" else SEVERITY,
            camera_health=f"{hs[0].score:.4f}", flags="|".join(hs[0].flags),
            mean_camera_health_3cam=f"{np.mean([h.score for h in hs]):.4f}",
            scene_trust_3cam=f"{trust:.4f}", untrusted=untrusted))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=str(ROOT / "results" / "tables" / "monitor_baseline.csv"))
    p.add_argument("--frames", default=None, help="folder of real frames (data/frames); default is the synthetic frame")
    a = p.parse_args()
    if a.frames:
        from monitor_frames import run_tool, to_md
        print(to_md(run_tool(a.frames, ["all_off"], "monitor_real_baseline", "All fixes off (baseline).")))
        return
    cfg = yaml.safe_load(open(a.config)) if a.config else None
    rows = run(cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: v for k, v in r.items()})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
