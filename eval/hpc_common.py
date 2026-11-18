"""Shared helpers for the HPC3 (mmdetection3d v1.4 BEVFusion) evaluation scripts.

The model build, pixel-space conversion and subset nuScenes scoring are reused from
Kathleen's attacks/run_attack_sweep.py, so every number in the report comes from the
same model setup. The array helpers at the bottom are NumPy-only and unit-tested on any machine.

Image layout note: the model-input images are already resized/cropped by the test
pipeline (256x704 for this config), so corruptions are applied at that resolution,
not at the raw 1600x900. All our corruptions treat the colour channels alike, so
RGB vs. BGR order does not change them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "attacks", ROOT / "ros2_ws" / "src" / "fault_injector", ROOT / "ros2_ws" / "src" / "trust_monitor"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fault_injector import corruptions  # noqa: E402
from trust_monitor import health  # noqa: E402

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


# ----------------------------------------------------------------------------- mmdet3d side (HPC3 only)

def build_model(modality: str, ckpt_dir: str):
    """(cfg, model) for camera | lidar | fused, built exactly as the attack sweep builds it."""
    from run_attack_sweep import build

    class _Args:
        pass
    a = _Args()
    a.ckpt_dir = ckpt_dir
    return build(modality, a)


def build_subset_loader(cfg, indices: list[int], workers: int = 4):
    """DataLoader over chosen val indices, keeping original sample indices (see run_attack_sweep.build_loader)."""
    import torch
    from mmengine.dataset import pseudo_collate
    from mmdet3d.registry import DATASETS

    full = DATASETS.build(cfg.test_dataloader.dataset)
    tokens = [full.get_data_info(i)["token"] for i in indices]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(full, indices), batch_size=1, shuffle=False,
                                         num_workers=workers, collate_fn=pseudo_collate)
    return full, loader, tokens


def all_sample_tokens(cfg) -> list[str]:
    """Sample token for every val index, in dataset order."""
    from mmdet3d.registry import DATASETS

    full = DATASETS.build(cfg.test_dataloader.dataset)
    return [full.get_data_info(i)["token"] for i in range(len(full))]


def sample_to_scene(dataroot: str, version: str) -> dict[str, str]:
    """sample_token -> scene_token, from the nuScenes devkit."""
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    return {s["token"]: s["scene_token"] for s in nusc.sample}


# ----------------------------------------------------------------------------- NumPy-only (tested on any machine)

def select_indices(sample_tokens: list[str], keep_scenes: set[str] | None,
                   s2s: dict[str, str] | None, max_frames: int) -> list[int]:
    """Dataset indices whose scene is in keep_scenes (all if None), thinned evenly to max_frames (0 = no limit)."""
    if keep_scenes is None:
        idx = list(range(len(sample_tokens)))
    else:
        idx = [i for i, t in enumerate(sample_tokens) if s2s.get(t) in keep_scenes]
    if max_frames and len(idx) > max_frames:
        pick = np.linspace(0, len(idx) - 1, max_frames).round().astype(int)
        idx = [idx[j] for j in pick]
    return idx


def corrupt_images(pixels: np.ndarray, corruption: str, severity: int,
                   cameras: list[int] | None = None, drop_cameras: list[int] | None = None) -> np.ndarray:
    """Apply a corruption to model-input images in [0, 1].

    pixels: (N_cams, 3, H, W) float in [0, 1]. Returns the same shape and dtype.
    cameras: which camera indices to corrupt (default: all).
    drop_cameras: for corruption='drop', which cameras go black (default: [0] = CAM_FRONT).
    """
    if corruption == "none":
        return pixels
    targets = (drop_cameras if drop_cameras is not None else [0]) if corruption == "drop" else \
        (cameras if cameras is not None else list(range(pixels.shape[0])))
    out = pixels.copy()
    for c in targets:
        img = (np.transpose(pixels[c], (1, 2, 0)) * 255.0).round().clip(0, 255).astype(np.uint8)
        img = corruptions.apply(np.ascontiguousarray(img), corruption, severity)
        out[c] = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
    return out.astype(pixels.dtype, copy=False)


def camera_health_scores(pixels: np.ndarray, cfg: dict | None = None) -> tuple[list[float], list[list[str]]]:
    """Trust-monitor camera health for each camera of (N_cams, 3, H, W) images in [0, 1]."""
    scores, flags = [], []
    for c in range(pixels.shape[0]):
        img = (np.transpose(pixels[c], (1, 2, 0)) * 255.0).round().clip(0, 255).astype(np.uint8)
        h = health.camera_health(np.ascontiguousarray(img), cfg)
        scores.append(h.score)
        flags.append(h.flags)
    return scores, flags
