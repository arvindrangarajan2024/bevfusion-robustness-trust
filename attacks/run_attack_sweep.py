"""Sweep attack strength across modalities and record mAP/NDS.

  python attacks/run_attack_sweep.py --modality camera fused --attack pgd --eps 0 1 2 4 8 \
      --dataroot data/nuscenes --version v1.0-mini --out results/attacks

eps is given in 0–255 pixel units and converted to [0, 1] internally.
Writes results/attacks/<attack>_sweep.csv with columns: modality, attack, eps, mAP, NDS.
The plotting step lives in eval/plot_results.py.

Status: CLI and output format are fixed; the per-frame loop is TODO(Kathleen).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["camera", "fused"], choices=["camera", "lidar", "fused"],
                   help="lidar only makes sense if you attack points; images-only attacks leave it unchanged")
    p.add_argument("--attack", default="pgd", choices=["fgsm", "pgd"])
    p.add_argument("--eps", nargs="+", type=float, default=[0, 1, 2, 4, 8])
    p.add_argument("--steps", type=int, default=10, help="PGD iterations")
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--max-frames", type=int, default=None, help="limit frames for quick runs")
    p.add_argument("--out", default="results/attacks")
    return p.parse_args()


def evaluate(modality: str, attack: str, eps: float, args) -> dict:
    """Run the attacked model over the split and return {'mAP': ..., 'NDS': ...}.

    TODO(Kathleen):
      1. model = BEVFusionModel(modality)            (ros2_ws/src/bev_perception/bev_perception/model_wrapper.py)
      2. for each sample: batch = model.preprocess(frame); build loss_fn from the head's pre-NMS scores
      3. adv = fgsm(...) or pgd(...) on batch['img'] with eps/255
      4. collect model outputs on adv, convert to nuScenes submission format
      5. score with nuscenes.eval.detection.evaluate.DetectionEval (see eval/evaluate_modalities.py)
    """
    raise NotImplementedError


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.attack}_sweep.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modality", "attack", "eps", "mAP", "NDS"])
        w.writeheader()
        for modality in args.modality:
            for eps in args.eps:
                m = evaluate(modality, args.attack, eps, args)
                w.writerow({"modality": modality, "attack": args.attack, "eps": eps, **m})
                print(f"{modality:6s} {args.attack} eps={eps:>4}: mAP={m['mAP']:.4f} NDS={m['NDS']:.4f}")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
