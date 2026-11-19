"""Before/after table for the slide-9 fixes on the synthetic frame -> results/tables/monitor_before_after.{csv,md}.

Columns: camera_health_cam1 = camera health of the first camera (the dead one in 1_cam_dead);
mean_camera_health_3cam = mean over the 3 cameras; scene_trust = 0.6*mean health + 0.4*consistency (1.0), plus the
worst-camera cap in the "after" runs.
Mechanism check only: the synthetic frame is not nuScenes and the fix thresholds are uncalibrated placeholders.
"""
import csv
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_baseline import ROOT, run  # noqa: E402

import argparse  # noqa: E402

_p = argparse.ArgumentParser()
_p.add_argument("--frames", default=None, help="folder of real frames (data/frames); default is the synthetic frame")
_args = _p.parse_args()
if _args.frames:
    from monitor_frames import run_tool, to_md
    print(to_md(run_tool(_args.frames, ["all_off", "all_on"], "monitor_real_before_after",
                         "all_off = before, all_on = after (all three fixes).")))
    sys.exit(0)

before = run(None)
after = run(yaml.safe_load(open(ROOT / "configs" / "monitor_fixes.yaml")))
out = ROOT / "results" / "tables"
cols = ["condition",
        "camera_health_cam1_before", "camera_health_cam1_after",
        "mean_camera_health_3cam_before", "mean_camera_health_3cam_after",
        "scene_trust_before", "scene_trust_after",
        "untrusted_before", "untrusted_after", "flags_after"]
rows = [dict(condition=b["condition"],
             camera_health_cam1_before=b["camera_health"], camera_health_cam1_after=a["camera_health"],
             mean_camera_health_3cam_before=b["mean_camera_health_3cam"],
             mean_camera_health_3cam_after=a["mean_camera_health_3cam"],
             scene_trust_before=b["scene_trust_3cam"], scene_trust_after=a["scene_trust_3cam"],
             untrusted_before=b["untrusted"], untrusted_after=a["untrusted"], flags_after=a["flags"])
        for b, a in zip(before, after)]
with open(out / "monitor_before_after.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
(out / "monitor_before_after.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
