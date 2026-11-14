"""Split nuScenes scenes into day/night and clear/rain using their text descriptions.

  python eval/split_scenes.py --dataroot data/nuscenes --version v1.0-mini --out results/splits.json

Output: {"day_clear": [scene_token, ...], "day_rain": [...], "night_clear": [...], "night_rain": [...]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def classify(description: str) -> tuple[str, str]:
    d = description.lower()
    light = "night" if "night" in d else "day"
    weather = "rain" if "rain" in d else "clear"
    return light, weather


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--out", default="results/splits.json")
    args = p.parse_args()

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    splits: dict[str, list[str]] = {k: [] for k in ("day_clear", "day_rain", "night_clear", "night_rain")}
    for scene in nusc.scene:
        light, weather = classify(scene["description"])
        splits[f"{light}_{weather}"].append(scene["token"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(splits, indent=2))
    for k, v in splits.items():
        print(f"{k:12s} {len(v):4d} scenes")


if __name__ == "__main__":
    main()
