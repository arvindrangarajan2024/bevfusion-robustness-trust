"""Derive monitor thresholds from CLEAN frames, split by scene (CPU only).

  python tools/calibrate_monitor.py --frames DIR --out configs/monitor_calibrated.yaml

DIR holds one sub-folder per scene (scene name = folder name) with that scene's clean camera images.
Scenes are sorted and every `--holdout-every`-th one is held out: thresholds come from the remaining
scenes only, and the held-out scenes are used to report how many clean frames the thresholds would flag.

Rules calibrated:
  haze.contrast_ok         = 5th percentile of clean contrast (grey std)
  haze.contrast_zero       = contrast_ok / 4
  glare.frac_ok            = 99th percentile of clean saturated-pixel fraction
  glare.frac_zero          = max(0.20, 5 * frac_ok)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "trust_monitor"))
from trust_monitor import health  # noqa: E402

EXT = {".jpg", ".jpeg", ".png"}


def scene_stats(folder: Path, level: float):
    rows = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in EXT:
            img = cv2.imread(str(p))
            if img is not None:
                rows.append((health.image_stats(img)[2], health.saturated_fraction(img, level)))
    return rows


def calibrate(frames_dir: Path, holdout_every: int = 4, level: float = 250):
    scenes = sorted(d for d in frames_dir.iterdir() if d.is_dir())
    held = scenes[holdout_every - 1::holdout_every]
    fit = [s for s in scenes if s not in held]
    if not fit:
        raise ValueError("no scenes left to calibrate on")
    fit_rows = [r for s in fit for r in scene_stats(s, level)]
    contrast = np.array([r[0] for r in fit_rows])
    sat = np.array([r[1] for r in fit_rows])
    c_ok = float(np.percentile(contrast, 5))
    f_ok = float(np.percentile(sat, 99))
    cfg = {"camera_health": {
        "haze": {"enabled": True, "contrast_ok": round(c_ok, 2), "contrast_zero": round(c_ok / 4, 2)},
        "glare": {"enabled": True, "saturation_level": level, "frac_ok": round(f_ok, 4),
                  "frac_zero": round(max(0.20, 5 * f_ok), 4)}}}
    held_rows = [r for s in held for r in scene_stats(s, level)]
    report = dict(fit_scenes=[s.name for s in fit], heldout_scenes=[s.name for s in held],
                  n_fit_frames=len(fit_rows), n_heldout_frames=len(held_rows))
    if held_rows:
        report["heldout_clean_flagged_haze"] = float(np.mean([r[0] < c_ok for r in held_rows]))
        report["heldout_clean_flagged_glare"] = float(np.mean([r[1] > f_ok for r in held_rows]))
    return cfg, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--out", default=str(ROOT / "configs" / "monitor_calibrated.yaml"))
    p.add_argument("--holdout-every", type=int, default=4)
    a = p.parse_args()
    cfg, rep = calibrate(Path(a.frames), a.holdout_every)
    header = ("# Calibrated on clean frames from scenes: " + ", ".join(rep["fit_scenes"]) +
              f"\n# Held-out scenes (not used to fit): {', '.join(rep['heldout_scenes'])}\n")
    Path(a.out).write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    print(rep)


if __name__ == "__main__":
    main()
