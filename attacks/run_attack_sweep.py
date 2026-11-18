"""Sweep attack strength across modalities and record mAP/NDS (mmdetection3d 1.4 BEVFusion, SJSU HPC3).

Run from inside an mmdetection3d v1.4.0 checkout (so `projects.BEVFusion` and `data/nuscenes` resolve):

  cd /data/cmpe249-fa26/students/$USER/mmdetection3d
  export PYTHONPATH=$PWD:$PYTHONPATH
  python /path/to/repo/attacks/run_attack_sweep.py \
      --modality fused camera lidar --attack pgd --eps 0 1 2 4 8 \
      --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt \
      --max-frames 300 --out /data/cmpe249-fa26/students/$USER/results/attacks

eps is given in 0-255 pixel units and converted to [0, 1] internally.

Modalities:
  fused   LiDAR + camera checkpoint, camera images attacked
  camera  same checkpoint with the LiDAR BEV features zeroed (camera-reliant stand-in;
          the mmdet3d port has no camera-only checkpoint)
  lidar   LiDAR-only checkpoint; image attacks cannot touch it, so it is run once
          clean and reported as a flat reference for every eps

Outputs in --out:
  <attack>_sweep.csv                      modality, attack, eps, mAP, NDS, n_frames
  frames/<modality>_<attack>_eps<e>.pkl   per-frame predictions for the trust monitor
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fgsm_pgd import detection_loss, fgsm, pgd  # noqa: E402

CONFIGS = {
    "fused": ("projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
              "bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth"),
    "lidar": ("projects/BEVFusion/configs/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
              "bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933.pth"),
}
CONFIGS["camera"] = CONFIGS["fused"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["fused", "camera", "lidar"], choices=["camera", "lidar", "fused"])
    p.add_argument("--attack", default="pgd", choices=["fgsm", "pgd"])
    p.add_argument("--eps", nargs="+", type=float, default=[0, 1, 2, 4, 8])
    p.add_argument("--steps", type=int, default=10, help="PGD iterations")
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--max-frames", type=int, default=300, help="evenly spaced val frames; 0 = full val")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/attacks")
    return p.parse_args()


# model / data

def build(modality: str, args):
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmdet3d.registry import MODELS

    cfg_path, ckpt = CONFIGS[modality]
    cfg = Config.fromfile(cfg_path)          # also imports projects.BEVFusion via custom_imports
    init_default_scope("mmdet3d")
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(Path(args.ckpt_dir) / ckpt), map_location="cpu")
    model.cuda().eval()
    for prm in model.parameters():           # weights are never changed or differentiated
        prm.requires_grad_(False)
    if modality == "camera":
        zero_lidar(model)
    return cfg, model


def zero_lidar(model):
    """Remove every LiDAR contribution so only the camera branch drives the detections.

    Two paths carry LiDAR in BEVFusion: (1) the LiDAR BEV feature map, which we replace with
    zeros, and (2) the camera branch's depth transform, which projects LiDAR points into the
    images as a depth prior. We hand the camera branch empty point clouds to cut path (2).
    """
    def hook(_mod, _inp, out):
        if isinstance(out, torch.Tensor):
            return torch.zeros_like(out)
        if isinstance(out, (tuple, list)):
            return type(out)(torch.zeros_like(o) if isinstance(o, torch.Tensor) else o for o in out)
        return out
    model.pts_middle_encoder.register_forward_hook(hook)

    orig_img_feat = model.extract_img_feat

    def img_feat_without_points(x, points, *a, **k):
        return orig_img_feat(x, [p[:0] for p in points], *a, **k)
    model.extract_img_feat = img_feat_without_points


def build_loader(cfg, args):
    from mmengine.dataset import pseudo_collate
    from mmdet3d.registry import DATASETS

    # Build the FULL val set and select frames with torch Subset, not mmengine's `indices`:
    # with `indices`, each frame's sample_idx becomes its position in the subset, and the nuScenes
    # metric then looks up the wrong sample token. Subset keeps the original index.
    full = DATASETS.build(cfg.test_dataloader.dataset)
    n = len(full)
    if args.max_frames and args.max_frames < n:
        idx = np.linspace(0, n - 1, args.max_frames).round().astype(int).tolist()
    else:
        idx = list(range(n))
    tokens = [full.get_data_info(i)["token"] for i in idx]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(full, idx), batch_size=1, shuffle=False,
                                         num_workers=args.workers, collate_fn=pseudo_collate)
    return full, loader, tokens


# pixel space <-> model space

def to_pixels(model, imgs):
    """Model-input images -> [0, 1]. Undoes the data preprocessor's mean/std if it applied them."""
    dp = model.data_preprocessor
    if getattr(dp, "_enable_normalize", False):
        imgs = imgs * dp.std + dp.mean       # buffers shaped (3, 1, 1); broadcast over (B, N, 3, H, W)
    return (imgs / 255.0).clamp(0, 1)


def from_pixels(model, x):
    dp = model.data_preprocessor
    imgs = x * 255.0
    if getattr(dp, "_enable_normalize", False):
        imgs = (imgs - dp.mean) / dp.std
    return imgs


def _dicts(o):
    if isinstance(o, dict):
        yield o
    elif isinstance(o, (list, tuple)):
        for i in o:
            yield from _dicts(i)


def head_scores(model, inputs, metas):
    """Pre-NMS class scores of the TransFusion head, with grad: sigmoid(query cls) * query heatmap score."""
    feats = model.extract_feat(inputs, metas)
    preds = model.bbox_head(feats, metas)
    d = [x for x in _dicts(preds) if "heatmap" in x][-1]   # last decoder layer
    s = d["heatmap"].sigmoid()
    if "query_heatmap_score" in d:
        s = s * d["query_heatmap_score"]
    return s


# trust-monitor camera health

_HEALTH_FN = None


def camera_health(pixels):
    """Per-camera health (brightness/sharpness monitor) of (1, N, 3, H, W) images in [0, 1].

    Uses eval/hpc_common.camera_health_scores (Adam's trust_monitor), the same function the
    corruption runs use, so attacked and corrupted frames are scored identically.
    Returns (None, None) for LiDAR-only runs or if the monitor code is not available.
    """
    global _HEALTH_FN
    if pixels is None:
        return None, None
    if _HEALTH_FN is None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
            from hpc_common import camera_health_scores
            _HEALTH_FN = camera_health_scores
        except Exception as e:                      # keep the attack running even without the monitor
            print(f"  camera health unavailable ({e}); continuing without it", flush=True)
            _HEALTH_FN = False
    if not _HEALTH_FN:
        return None, None
    return _HEALTH_FN(pixels[0].detach().cpu().numpy())


# one (modality, attack, eps) run

def run_split(model, cfg, full_ds, loader, tokens, attack, eps, args):
    """Attack every frame, predict on the result, return (metrics, per-frame records)."""
    from mmengine.evaluator import Evaluator
    from mmdet3d.registry import METRICS

    metric = METRICS.build(cfg.test_evaluator)
    metric.dataset_meta = full_ds.metainfo
    evaluator = Evaluator(metric)
    frames = []
    eps01 = eps / 255.0

    for i, batch in enumerate(loader):
        t0 = time.time()
        data = model.data_preprocessor(batch, False)
        inputs, samples = data["inputs"], data["data_samples"]
        metas = [s.metainfo for s in samples]

        if eps > 0 and "imgs" in inputs:
            clean = to_pixels(model, inputs["imgs"]).detach()
            if i == 0:
                print(f"  pixel range check: min={clean.min().item():.3f} max={clean.max().item():.3f} "
                      f"shape={tuple(clean.shape)}  (expect ~0..1)", flush=True)

            def loss_fn(x):
                return detection_loss(head_scores(model, {**inputs, "imgs": from_pixels(model, x)}, metas))

            adv = fgsm(clean, loss_fn, eps01) if attack == "fgsm" else pgd(clean, loss_fn, eps01, steps=args.steps)
            inputs = {**inputs, "imgs": from_pixels(model, adv)}
            linf = (adv - clean).abs().max().item() * 255
            seen = adv                                     # the images the model actually sees
        else:
            linf = 0.0
            seen = to_pixels(model, inputs["imgs"]).detach() if "imgs" in inputs else None
        cam_health, cam_flags = camera_health(seen)

        with torch.no_grad():
            out = model(inputs, samples, mode="predict")
        evaluator.process(data_samples=out, data_batch=batch)

        p = out[0].pred_instances_3d
        frames.append(dict(sample_token=tokens[i], eps=eps, attack=attack,
                           boxes_3d=p.bboxes_3d.tensor.cpu().numpy(),
                           scores=p.scores_3d.cpu().numpy(), labels=p.labels_3d.cpu().numpy(),
                           camera_health=cam_health, camera_flags=cam_flags,
                           linf_norm=linf, runtime_s=time.time() - t0))
        if i % 25 == 0:
            h = "-" if cam_health is None else f"{np.mean(cam_health):.2f}"
            print(f"  frame {i}/{len(loader)}  {frames[-1]['runtime_s']:.1f}s  linf={linf:.2f}  "
                  f"mean health={h}", flush=True)

    with subset_gt(set(tokens)):
        res = evaluator.evaluate(len(loader.dataset))
    m = {"mAP": _pick(res, "mAP"), "NDS": _pick(res, "NDS")}
    return m, frames


def _pick(res, key):
    hits = [v for k, v in res.items() if k.endswith(key)]
    return float(hits[0]) if hits else float("nan")


class subset_gt:
    """nuScenes eval asserts predictions cover the whole split; restrict GT to the frames we ran.

    DetectionEval loads predictions first, then GT, so we record the predicted sample tokens
    and keep only those GT samples. Prints a check that they match the tokens this script ran.
    """
    def __init__(self, run_tokens):
        self.run_tokens = set(run_tokens)

    def __enter__(self):
        import nuscenes.eval.detection.evaluate as nde
        self.nde = nde
        self.orig_lp, self.orig_lg = nde.load_prediction, nde.load_gt
        state = {}

        def load_prediction_rec(*a, **k):
            pred, meta = self.orig_lp(*a, **k)
            state["pred"] = set(pred.sample_tokens)
            return pred, meta

        def load_gt_subset(*a, **k):
            gt = self.orig_lg(*a, **k)
            keep = state.get("pred", self.run_tokens)
            gt.boxes = {t: b for t, b in gt.boxes.items() if t in keep}
            print(f"  subset eval: {len(keep)} predicted samples, {len(gt.boxes)} kept GT samples, "
                  f"{len(keep & self.run_tokens)} match the frames this script ran", flush=True)
            return gt

        nde.load_prediction, nde.load_gt = load_prediction_rec, load_gt_subset

    def __exit__(self, *exc):
        self.nde.load_prediction, self.nde.load_gt = self.orig_lp, self.orig_lg


# main

def main():
    args = parse_args()
    torch.manual_seed(0)                     # PGD's random start: same perturbations on every rerun
    np.random.seed(0)
    out_dir = Path(args.out)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.attack}_sweep.csv"

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modality", "attack", "eps", "mAP", "NDS", "n_frames"])
        w.writeheader()
        for modality in args.modality:
            cfg, model = build(modality, args)
            full_ds, loader, tokens = build_loader(cfg, args)
            eps_list = [0.0] if modality == "lidar" else args.eps
            for eps in eps_list:
                print(f"[{modality}] {args.attack} eps={eps}", flush=True)
                m, frames = run_split(model, cfg, full_ds, loader, tokens, args.attack, eps, args)
                with open(out_dir / "frames" / f"{modality}_{args.attack}_eps{eps:g}.pkl", "wb") as pf:
                    pickle.dump([dict(fr, model=modality) for fr in frames], pf)
                rows = [eps] if modality != "lidar" else args.eps   # lidar: same clean number for every eps
                for e in rows:
                    w.writerow({"modality": modality, "attack": args.attack, "eps": e, **m, "n_frames": len(tokens)})
                f.flush()
                print(f"{modality:6s} {args.attack} eps={eps:>4}: mAP={m['mAP']:.4f} NDS={m['NDS']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()