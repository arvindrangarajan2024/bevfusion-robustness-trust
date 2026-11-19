"""Before/after table for the slide-9 fixes on the synthetic frame -> results/tables/monitor_before_after.{csv,md}.

Mechanism check only: the synthetic frame is not nuScenes and the fix thresholds are uncalibrated placeholders.
"""
import csv
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_baseline import ROOT, run  # noqa: E402

before = run(None)
after = run(yaml.safe_load(open(ROOT / "configs" / "monitor_fixes.yaml")))
out = ROOT / "results" / "tables"
cols = ["condition", "cam_health_before", "cam_health_after", "scene_trust_before", "scene_trust_after",
        "untrusted_before", "untrusted_after", "flags_after"]
rows = [dict(condition=b["condition"], cam_health_before=b["camera_health"], cam_health_after=a["camera_health"],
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
