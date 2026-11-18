"""Qualitative example: one nuScenes frame, clean vs. PGD-attacked, with the fused model's 3D boxes.

Run from inside the mmdetection3d v1.4.0 checkout (same setup as run_attack_sweep.py), on a GPU:

  cd /data/cmpe249-fa26/students/$USER/mmdetection3d
  export PYTHONPATH=$PWD:$PYTHONPATH
  python /path/to/repo/attacks/visualize_attack.py \
      --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt --eps 8 \
      --out /path/to/repo/results/attacks/example_attack.png

What it does:
  1. Runs the clean fused model on --scan candidate val frames (the same evenly spaced frames
     as the sweep) and picks the frame with the most confident detections.
  2. Attacks that frame's six camera images with PGD (same settings as the sweep).
  3. Draws the front camera (clean | attacked | amplified difference) and, below it,
     a top-down view of every detection before and after, over the LiDAR points.
  4. Prints detection counts and the trust monitor's camera health for both versions.

If the colours look swapped (orange sky, blue skin), rerun with --swap-rb.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fgsm_pgd import pgd  # noqa: E402
from run_attack_sweep import (build, camera_health, detection_loss, from_pixels,  # noqa: E402
                              head_scores, to_pixels)

CAMERAS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--eps", type=float, default=8, help="0-255 pixel units")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--scan", type=int, default=20, help="candidate frames to scan for a busy scene")
    p.add_argument("--max-frames", type=int, default=300, help="frame grid the candidates come from")
    p.add_argument("--index", type=int, default=None, help="force a specific val index instead of scanning")
    p.add_argument("--camera", default=None, choices=CAMERAS, help="force a camera instead of auto-picking")
    p.add_argument("--score-thr", type=float, default=0.3, help="detections drawn/counted above this score")
    p.add_argument("--swap-rb", action="store_true", help="flip the colour-order guess for display")
    p.add_argument("--bev-range", type=float, default=54.0, help="metres shown around the car in the top-down view")
    p.add_argument("--cam-boxes", action="store_true", help="also draw boxes on the camera image (experimental)")
    p.add_argument("--out", default="results/attacks/example_attack.png")
    return p.parse_args()


# ----------------------------------------------------------------------------- data

def load_batches(cfg, indices):
    from mmengine.dataset import pseudo_collate
    from mmdet3d.registry import DATASETS
    full = DATASETS.build(cfg.test_dataloader.dataset)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(full, indices), batch_size=1,
                                         shuffle=False, num_workers=2, collate_fn=pseudo_collate)
    return full, loader


def predict(model, batch, imgs=None):
    """Fused prediction; optionally replace the camera images (model-input space)."""
    with torch.no_grad():
        data = model.data_preprocessor(batch, False)
        inputs, samples = data["inputs"], data["data_samples"]
        if imgs is not None:
            inputs = {**inputs, "imgs": imgs}
        out = model(inputs, samples, mode="predict")
    return out[0].pred_instances_3d, inputs, samples


def confident(pred, thr):
    keep = pred.scores_3d > thr
    return pred.bboxes_3d[keep], pred.scores_3d[keep]


# ----------------------------------------------------------------------------- projection

def projection_matrices(meta):
    """LiDAR -> model-input image (after resize/crop) for each camera, or None if not available."""
    if "lidar2img" not in meta:
        return None
    l2i = np.asarray(meta["lidar2img"], dtype=np.float64)
    aug = np.asarray(meta["img_aug_matrix"], dtype=np.float64) if "img_aug_matrix" in meta else None
    return [aug[c] @ l2i[c] if aug is not None else l2i[c] for c in range(l2i.shape[0])]


def project_boxes(boxes, mat, h, w):
    """List of (8, 2) pixel corner arrays for boxes fully in front of the camera and overlapping the image."""
    if mat is None or len(boxes) == 0:
        return []
    corners = boxes.corners.cpu().numpy()                     # (N, 8, 3)
    out = []
    for c in corners:
        pts = np.concatenate([c, np.ones((8, 1))], axis=1) @ mat.T
        z = pts[:, 2]
        if (z < 0.5).any():
            continue
        uv = pts[:, :2] / z[:, None]
        if uv[:, 0].max() < 0 or uv[:, 0].min() > w or uv[:, 1].max() < 0 or uv[:, 1].min() > h:
            continue
        out.append(uv)
    return out


# ----------------------------------------------------------------------------- drawing

def to_display(chw, swap):
    img = np.transpose(chw, (1, 2, 0))
    return img[..., ::-1] if swap else img


def draw(ax, img, boxes_uv, title, color):
    ax.imshow(np.clip(img, 0, 1))
    for uv in boxes_uv:
        for a, b in EDGES:
            ax.plot([uv[a, 0], uv[b, 0]], [uv[a, 1], uv[b, 1]], color=color, lw=1.4)
    h, w = img.shape[:2]
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    ax.axis("off")


def draw_bev(ax, pts, boxes, color, title, rng):
    """Top-down view in the nuScenes LiDAR frame (x right, y forward), so forward is up. Points gray, boxes outlined."""
    ax.set_facecolor("#fcfcfb")
    ax.scatter(pts[:, 0], pts[:, 1], s=0.15, c="#a3a29c", linewidths=0, rasterized=True)
    if len(boxes):
        corners = boxes.corners.detach().cpu().numpy()[:, [0, 3, 7, 4], :2]   # bottom face, (N, 4, 2)
        for c in corners:
            poly = np.vstack([c, c[:1]])
            ax.plot(poly[:, 0], poly[:, 1], color=color, lw=1.6)
    ax.plot([0], [0], marker="^", ms=9, color="#0b0b0b")                     # ego car
    ax.set_xlim(-rng, rng)
    ax.set_ylim(-rng, rng)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#e4e3df")
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    class _A:  # build() only needs ckpt_dir
        ckpt_dir = args.ckpt_dir
    cfg, model = build("fused", _A)

    from mmdet3d.registry import DATASETS
    n = len(DATASETS.build(cfg.test_dataloader.dataset))
    if args.index is not None:
        candidates = [args.index]
    else:
        grid = np.linspace(0, n - 1, args.max_frames).round().astype(int).tolist()
        step = max(1, len(grid) // args.scan)
        candidates = grid[::step][: args.scan]
    _, loader = load_batches(cfg, candidates)

    # 1. pick the busiest frame
    best = None
    for idx, batch in zip(candidates, loader):
        pred, _, _ = predict(model, batch)
        k = int((pred.scores_3d > args.score_thr).sum())
        print(f"  candidate val index {idx}: {k} detections > {args.score_thr}", flush=True)
        if best is None or k > best[1]:
            best = (idx, k, batch)
    idx, _, batch = best
    print(f"chosen val index {idx}", flush=True)

    # 2. clean prediction + PGD attack on all six cameras
    clean_pred, inputs, samples = predict(model, batch)
    metas = [s.metainfo for s in samples]
    clean = to_pixels(model, inputs["imgs"]).detach()
    eps01 = args.eps / 255.0

    def loss_fn(x):
        return detection_loss(head_scores(model, {**inputs, "imgs": from_pixels(model, x)}, metas))
    adv = pgd(clean, loss_fn, eps01, steps=args.steps)
    adv_pred, _, _ = predict(model, batch, imgs=from_pixels(model, adv))
    linf = (adv - clean).abs().max().item() * 255

    clean_boxes, _ = confident(clean_pred, args.score_thr)
    adv_boxes, _ = confident(adv_pred, args.score_thr)
    h_clean, _ = camera_health(clean)
    h_adv, _ = camera_health(adv)

    # 3. camera to show (boxes are drawn top-down, so no camera projection is needed)
    clean_np, adv_np = clean[0].cpu().numpy(), adv[0].cpu().numpy()      # (6, 3, H, W)
    H, W = clean_np.shape[2:]
    cam = CAMERAS.index(args.camera or "CAM_FRONT")
    uv_clean = uv_adv = []
    if args.cam_boxes:                                                    # optional, experimental overlay
        mats = projection_matrices(metas[0])
        m = mats[cam] if mats else None
        uv_clean, uv_adv = project_boxes(clean_boxes, m, H, W), project_boxes(adv_boxes, m, H, W)

    pts = inputs["points"][0].detach().cpu().numpy()[:, :3]
    pts = pts[(np.abs(pts[:, 0]) < args.bev_range) & (np.abs(pts[:, 1]) < args.bev_range)][::3]

    # 4. draw: top row = camera view, bottom row = bird's-eye view of all detections
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    swap = bool(getattr(model.data_preprocessor, "_channel_conversion", False))   # checked on HPC3 output
    if args.swap_rb:
        swap = not swap
    diff = adv_np[cam] - clean_np[cam]
    amp = 0.5 / eps01
    diff_img = 0.5 + diff * amp
    hc = "-" if h_clean is None else f"{np.mean(h_clean):.2f}"
    ha = "-" if h_adv is None else f"{np.mean(h_adv):.2f}"

    fig = plt.figure(figsize=(15, 7.6), facecolor="#fcfcfb")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.75], hspace=0.14, wspace=0.06)
    draw(fig.add_subplot(gs[0, 0]), to_display(clean_np[cam], swap), uv_clean,
         f"Clean · {CAMERAS[cam]}", "#1baf7a")
    draw(fig.add_subplot(gs[0, 1]), to_display(adv_np[cam], swap), uv_adv,
         f"PGD attacked · ε = {args.eps:g}/255", "#eb6834")
    draw(fig.add_subplot(gs[0, 2]), to_display(diff_img, swap), [],
         f"Difference × {amp:.0f} (invisible at × 1)", "#000000")
    draw_bev(fig.add_subplot(gs[1, 0]), pts, clean_boxes, "#1baf7a",
             f"Clean · {len(clean_boxes)} detections (top-down)", args.bev_range)
    draw_bev(fig.add_subplot(gs[1, 1]), pts, adv_boxes, "#eb6834",
             f"Attacked · {len(adv_boxes)} detections (top-down)", args.bev_range)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    summary = [
        ("Detections (all 6 cameras)", f"{len(clean_boxes)}  →  {len(adv_boxes)}"),
        ("Largest pixel change", f"{linf:.0f} / 255"),
        ("Monitor camera health", f"{hc}  →  {ha}"),
    ]
    y = 0.85
    for label, value in summary:
        ax.text(0.05, y, label, fontsize=12, color="#52514e", transform=ax.transAxes)
        ax.text(0.05, y - 0.09, value, fontsize=24, color="#0b0b0b", fontweight="bold", transform=ax.transAxes)
        y -= 0.28
    ax.text(0.05, 0.02, f"Fused BEVFusion · score > {args.score_thr} · LiDAR untouched\n"
            f"nuScenes val index {idx} · forward is up", fontsize=9.5, color="#52514e", transform=ax.transAxes)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)

    print(f"whole scene: {len(clean_boxes)} -> {len(adv_boxes)} detections > {args.score_thr}", flush=True)
    print(f"linf = {linf:.2f}/255 · monitor health {hc} -> {ha}", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()