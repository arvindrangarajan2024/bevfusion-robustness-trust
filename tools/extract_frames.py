"""Copy CAM_FRONT keyframes from nuScenes-mini to data/frames/ with a manifest (data/ is gitignored; never commit it).

  python tools/extract_frames.py [--dataroot data/nuscenes] [--out data/frames] [--every 4]

Takes every `--every`-th CAM_FRONT keyframe per scene. Condition is tagged from the scene description:
'rain' if it mentions rain (checked first), else 'night' if it mentions night, else 'day'.
Writes data/frames/manifest.csv: filename, scene, condition, sample_token.
"""
import argparse
import csv
import shutil
from pathlib import Path


def tag_condition(description: str) -> str:
    d = description.lower()
    if "rain" in d:
        return "rain"
    if "night" in d:
        return "night"
    return "day"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--out", default="data/frames")
    p.add_argument("--every", type=int, default=4)
    a = p.parse_args()

    from nuscenes import NuScenes
    nusc = NuScenes(version="v1.0-mini", dataroot=a.dataroot, verbose=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in nusc.scene:
        cond = tag_condition(scene["description"])
        tok, i = scene["first_sample_token"], 0
        while tok:
            sample = nusc.get("sample", tok)
            if i % a.every == 0:
                sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
                name = f"{scene['name']}_{cond}_{i:03d}_{tok[:8]}.jpg"
                shutil.copy2(Path(a.dataroot) / sd["filename"], out / name)
                rows.append(dict(filename=name, scene=scene["name"], condition=cond, sample_token=tok))
            tok, i = sample["next"], i + 1
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "scene", "condition", "sample_token"])
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["condition"]] = counts.get(r["condition"], 0) + 1
    print(f"copied {len(rows)} frames to {out}: {counts}")


if __name__ == "__main__":
    main()
