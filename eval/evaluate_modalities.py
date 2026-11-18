"""Camera vs. LiDAR vs. fused accuracy, per scene split and natural corruption (HPC3, mmdetection3d v1.4).

Run from inside the mmdetection3d v1.4.0 checkout, the same way as the attack sweep:

  cd /data/cmpe249-fa26/students/$USER/mmdetection3d
  export PYTHONPATH=$PWD:$PYTHONPATH
  python /path/to/repo/eval/split_scenes.py --dataroot data/nuscenes --version v1.0-trainval \
      --out /path/to/repo/results/splits.json
  python /path/to/repo/eval/evaluate_modalities.py \
      --modality fused camera lidar --corruption none fog dark glare blur drop --severity 3 \
      --splits /path/to/repo/results/splits.json --max-frames 300 \
      --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt \
      --out /data/cmpe249-fa26/students/$USER/results/modalities

Modalities match attacks/run_attack_sweep.py: "camera" is the fused checkpoint with LiDAR
zeroed (the mmdet3d port has no camera-only checkpoint). Image corruptions cannot affect
"lidar", so it runs clean once per split and that number is repeated for every corruption.

Outputs in --out:
  summary.csv                                  modality, split, corruption, severity, mAP, NDS, n_frames
  frames/<modality>_<split>_<corruption>_s<k>.pkl
      per-frame predictions + trust-monitor camera health, for validating the monitor
      (does low health line up with frames where accuracy drops?)
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_common as hc  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["fused", "camera", "lidar"], choices=["camera", "lidar", "fused"])
    p.add_argument("--corruption", nargs="+", default=["none"], choices=list(hc.corruptions.CORRUPTIONS))
    p.add_argument("--severity", type=int, default=3, choices=range(1, 6))
    p.add_argument("--drop-cameras", nargs="+", default=["CAM_FRONT"], choices=hc.CAMERAS)
    p.add_argument("--splits", default=None, help="JSON from eval/split_scenes.py; omit to use only 'all'")
    p.add_argument("--dataroot", default="data/nuscenes", help="for mapping samples to scenes (with --splits)")
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--max-frames", type=int, default=300, help="per split, evenly spaced; 0 = every frame")
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/modalities")
    return p.parse_args()


def run_condition(model, cfg, full_ds, loader, tokens, corruption, severity, drop_idx):
    """One (modality, split, corruption) pass: returns ({mAP, NDS}, per-frame records)."""
    import torch
    from mmengine.evaluator import Evaluator
    from mmdet3d.registry import METRICS
    from run_attack_sweep import _pick, from_pixels, subset_gt, to_pixels

    metric = METRICS.build(cfg.test_evaluator)
    metric.dataset_meta = full_ds.metainfo
    evaluator = Evaluator(metric)
    frames = []

    for i, batch in enumerate(loader):
        t0 = time.time()
        with torch.no_grad():
            data = model.data_preprocessor(batch, False)
            inputs, samples = data["inputs"], data["data_samples"]
            cam_health, cam_flags = None, None
            if "imgs" in inputs:
                pix = to_pixels(model, inputs["imgs"])            # (1, N, 3, H, W) in [0, 1]
                if corruption != "none":
                    bad = hc.corrupt_images(pix[0].cpu().numpy(), corruption, severity, drop_cameras=drop_idx)
                    pix = torch.from_numpy(bad).to(pix)[None]
                    inputs = {**inputs, "imgs": from_pixels(model, pix)}
                cam_health, cam_flags = hc.camera_health_scores(pix[0].cpu().numpy())
            out = model(inputs, samples, mode="predict")
        evaluator.process(data_samples=out, data_batch=batch)

        p = out[0].pred_instances_3d
        frames.append(dict(sample_token=tokens[i], corruption=corruption, severity=severity,
                           boxes_3d=p.bboxes_3d.tensor.cpu().numpy(),
                           scores=p.scores_3d.cpu().numpy(), labels=p.labels_3d.cpu().numpy(),
                           camera_health=cam_health, camera_flags=cam_flags,
                           runtime_s=time.time() - t0))
        if i % 25 == 0:
            h = "-" if cam_health is None else f"{np.mean(cam_health):.2f}"
            print(f"  frame {i}/{len(loader)}  {frames[-1]['runtime_s']:.1f}s  mean health={h}", flush=True)

    with subset_gt(set(tokens)):
        res = evaluator.evaluate(len(loader.dataset))
    return {"mAP": _pick(res, "mAP"), "NDS": _pick(res, "NDS")}, frames


def main():
    args = parse_args()
    import torch

    torch.manual_seed(0)
    out_dir = Path(args.out)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    drop_idx = [hc.CAMERAS.index(c) for c in args.drop_cameras]

    splits = {"all": None}
    if args.splits:
        splits.update({k: set(v) for k, v in json.loads(Path(args.splits).read_text()).items()})
    s2s = hc.sample_to_scene(args.dataroot, args.version) if args.splits else None

    out_csv = out_dir / "summary.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modality", "split", "corruption", "severity", "mAP", "NDS", "n_frames"])
        w.writeheader()
        for modality in args.modality:
            cfg, model = hc.build_model(modality, args.ckpt_dir)
            all_tokens = hc.all_sample_tokens(cfg)
            for split, scenes in splits.items():
                idx = hc.select_indices(all_tokens, scenes, s2s, args.max_frames)
                if not idx:
                    print(f"[{modality}] {split}: no frames, skipped", flush=True)
                    continue
                full_ds, loader, tokens = hc.build_subset_loader(cfg, idx, args.workers)
                runs = ["none"] if modality == "lidar" else args.corruption
                for corruption in runs:
                    sev = args.severity if corruption != "none" else 0
                    print(f"[{modality}] split={split} ({len(idx)} frames) corruption={corruption} s={sev}", flush=True)
                    m, frames = run_condition(model, cfg, full_ds, loader, tokens, corruption, sev, drop_idx)
                    with open(out_dir / "frames" / f"{modality}_{split}_{corruption}_s{sev}.pkl", "wb") as pf:
                        pickle.dump([dict(fr, model=modality, split=split) for fr in frames], pf)
                    # lidar: the clean number stands for every corruption (images never reach it)
                    for c in (args.corruption if modality == "lidar" else [corruption]):
                        w.writerow({"modality": modality, "split": split, "corruption": c,
                                    "severity": args.severity if c != "none" else 0, **m, "n_frames": len(idx)})
                    f.flush()
                    print(f"{modality:6s} {split:12s} {corruption:6s} mAP={m['mAP']:.4f} NDS={m['NDS']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
