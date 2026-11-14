"""Camera-only vs. LiDAR-only vs. fused: mAP/NDS per modality, optionally per split and corruption.

  python eval/evaluate_modalities.py --modality camera lidar fused --version v1.0-mini \
      --splits results/splits.json --corruption none fog dark --severity 3 --out results/modalities

Writes results/modalities/summary.csv with columns:
  modality, split, corruption, severity, mAP, NDS, mATE, mASE, mAOE, mAVE, mAAE

The quickest correct route is upstream's own evaluator:
  cd third_party/bevfusion && torchpack dist-run -np 1 python tools/test.py <config> <ckpt> --eval bbox
This script automates that across modalities and conditions and collects one table.

Status: CLI and output format are fixed; run_one() is TODO(Arvind).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

METRICS = ["mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["camera", "lidar", "fused"])
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--splits", default=None, help="JSON from eval/split_scenes.py; omit for the whole set")
    p.add_argument("--corruption", nargs="+", default=["none"])
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--out", default="results/modalities")
    return p.parse_args()


def run_one(modality: str, scene_tokens: list[str] | None, corruption: str, severity: int, args) -> dict:
    """Return {metric: value} for one configuration.

    TODO(Arvind): run BEVFusionModel over the samples in scene_tokens, apply
    fault_injector.corruptions.apply() to each image when corruption != 'none',
    write a nuScenes results JSON, and score it with
    nuscenes.eval.detection.evaluate.DetectionEval (config 'detection_cvpr_2019').
    """
    raise NotImplementedError


def main():
    args = parse_args()
    splits = {"all": None}
    if args.splits:
        import json
        splits = json.loads(Path(args.splits).read_text())

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "summary.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modality", "split", "corruption", "severity", *METRICS])
        w.writeheader()
        for modality in args.modality:
            for split, tokens in splits.items():
                if tokens is not None and not tokens:
                    continue  # e.g. no night_rain scenes in mini
                for corruption in args.corruption:
                    m = run_one(modality, tokens, corruption, args.severity, args)
                    w.writerow({"modality": modality, "split": split, "corruption": corruption,
                                "severity": args.severity if corruption != "none" else 0, **m})
                    print(f"{modality:6s} {split:12s} {corruption:6s} mAP={m['mAP']:.4f} NDS={m['NDS']:.4f}")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
