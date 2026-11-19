"""Per-fix ablation of the slide-9 fixes on the synthetic frame (CPU only).

  python tools/monitor_ablation.py   -> results/tables/monitor_ablation.{csv,md}

Severity 5 on the synthetic frame (seed 0), 3 cameras, detection consistency 1.0. Configs: all fixes off,
each fix alone, all on. Thresholds come unchanged from configs/monitor_fixes.yaml. Synthetic frame, uncalibrated.
"""
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_baseline import ROOT, SEVERITY, corruptions, health, synthetic_frame  # noqa: E402

CONDITIONS = ["dark", "blur", "fog", "glare", "1_cam_dead"]
CONFIGS = {  # name -> (glare, worst_camera_cap, haze)
    "all_off": (False, False, False),
    "glare_alone": (True, False, False),
    "cap_alone": (False, True, False),
    "haze_alone": (False, False, True),
    "all_on": (True, True, True),
}


def build_config(glare: bool, cap: bool, haze: bool) -> dict:
    """monitor_fixes.yaml with the three enabled flags set as requested. No threshold is changed."""
    cfg = copy.deepcopy(yaml.safe_load(open(ROOT / "configs" / "monitor_fixes.yaml")))
    cfg["camera_health"]["glare"]["enabled"] = glare
    cfg["camera_health"]["haze"]["enabled"] = haze
    cfg["scene_trust"]["worst_camera_cap"]["enabled"] = cap
    return cfg


def run(consistency: float = 1.0) -> list[dict]:
    img = synthetic_frame()
    rows = []
    for cond in CONDITIONS:
        frames = ([corruptions.drop(img), img, img] if cond == "1_cam_dead"
                  else [corruptions.apply(img, cond, SEVERITY)] * 3)
        for name, flags in CONFIGS.items():
            cfg = build_config(*flags)
            hs = [health.camera_health(f, cfg) for f in frames]
            trust, untrusted = health.scene_trust([h.score for h in hs], consistency, cfg)
            rows.append(dict(
                condition=cond, config=name, camera_health=f"{hs[0].score:.4f}",
                mean_camera_health=f"{np.mean([h.score for h in hs]):.4f}",
                scene_trust=f"{trust:.4f}", untrusted="yes" if untrusted else "no",
                camera_flags="|".join(hs[0].flags)))
    return rows


NOTES = """
camera_health is the health of camera 1 (the dead camera in 1_cam_dead); mean_camera_health is the mean over
the 3 cameras; scene_trust = 0.6 x mean camera health + 0.4 x consistency (1.0), then the cap if enabled.
Synthetic frame, severity 5, thresholds uncalibrated placeholders from `configs/monitor_fixes.yaml`.

Independence of the flags:
- The three flags are implemented independently in `health.py` (no flag reads another). The glare and haze rules
  change camera health; the worst-camera cap acts only on scene trust and never changes camera health.
- The effects are not independent in what they act on: the cap is applied to the camera scores the other two rules
  produce, so with glare or haze on, the cap sees the lowered scores.
- The haze rule also fires on the dark frame, not only on fog (dark: haze_alone vs all_off). It does not change
  blur, glare or the dead camera. `camera_flags` shows which rules fired.
"""


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=None, help="folder of real frames (data/frames); default is the synthetic frame")
    a = ap.parse_args()
    if a.frames:
        from monitor_frames import run_tool, to_md
        print(to_md(run_tool(a.frames, list(CONFIGS), "monitor_real_ablation",
                             "Configs: all_off, each fix alone, all_on."), ["corruption", "config", "group", "n_frames",
                             "camera_health_mean", "scene_trust_mean", "pct_untrusted"]))
        return
    rows = run()
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(out / "monitor_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    (out / "monitor_ablation.md").write_text("\n".join(md) + "\n" + NOTES)
    print("\n".join(md))


if __name__ == "__main__":
    main()
