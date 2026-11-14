"""Thin wrapper around upstream BEVFusion (third_party/bevfusion), with no ROS imports.

The ROS node, the evaluation scripts and the attack code all go through this one class,
so the three workstreams run exactly the same model code.

Status: interface defined; the model-loading and preprocessing bodies are TODO(Arvind).
Fill them in from the Week 2 reproduction: reuse the upstream test pipeline from
third_party/bevfusion/tools/test.py and the dataset config's `test_pipeline`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

# Upstream config + checkpoint per modality. Paths are relative to the repo root.
MODALITIES = {
    "camera": {
        "config": "third_party/bevfusion/configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml",
        "checkpoint": "checkpoints/camera-only-det.pth",
    },
    "lidar": {
        "config": "third_party/bevfusion/configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml",
        "checkpoint": "checkpoints/lidar-only-det.pth",
    },
    "fused": {
        "config": "third_party/bevfusion/configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml",
        "checkpoint": "checkpoints/bevfusion-det.pth",
    },
}


@dataclass
class Box3D:
    """One detection in the ego/LiDAR frame (metres, radians)."""
    center: tuple[float, float, float]  # x, y, z
    size: tuple[float, float, float]    # length, width, height
    yaw: float
    label: int                          # index into CLASSES
    score: float


@dataclass
class FrameInput:
    """One synchronized frame. Images are in camera order CAM_FRONT, CAM_FRONT_RIGHT, ..."""
    images: list[np.ndarray] | None       # six BGR uint8 (H, W, 3); None for lidar-only
    points: np.ndarray | None             # (N, >=4) x, y, z, intensity; None for camera-only
    cam_intrinsics: list[np.ndarray]      # six 3x3
    cam_to_lidar: list[np.ndarray]        # six 4x4
    lidar_to_ego: np.ndarray              # 4x4


class BEVFusionModel:
    def __init__(self, modality: str = "fused", repo_root: str | Path = ".",
                 device: str = "cuda:0", score_threshold: float = 0.1):
        if modality not in MODALITIES:
            raise ValueError(f"modality must be one of {list(MODALITIES)}")
        self.modality = modality
        self.repo_root = Path(repo_root)
        self.device = device
        self.score_threshold = score_threshold
        self.model = None
        self._load()

    def _load(self):
        cfg = self.repo_root / MODALITIES[self.modality]["config"]
        ckpt = self.repo_root / MODALITIES[self.modality]["checkpoint"]
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt} (see README, Setup step 3)")
        # TODO(Arvind): build the model the same way upstream tools/test.py does:
        #   from torchpack.utils.config import configs; from mmcv import Config
        #   from mmdet3d.models import build_model; from mmcv.runner import load_checkpoint
        #   configs.load(str(cfg), recursive=True); cfg = Config(recursive_eval(configs), filename=str(cfg))
        #   self.model = build_model(cfg.model); load_checkpoint(self.model, str(ckpt), map_location="cpu")
        #   self.model = MMDataParallel(self.model.to(self.device).eval(), device_ids=[0])
        raise NotImplementedError(f"BEVFusionModel._load: wire up upstream model build from {cfg} (see TODO)")

    def preprocess(self, frame: FrameInput) -> dict:
        """FrameInput → the batch dict the upstream model expects (img, points, lidar2image, ...)."""
        # TODO(Arvind): mirror the config's test_pipeline (resize/crop to 256x704, normalise,
        # voxelise points, build camera2lidar / lidar2image / img_aug_matrix). Keep it
        # differentiable w.r.t. `img` so attacks/ can backprop through it.
        raise NotImplementedError

    def infer(self, frame: FrameInput) -> list[Box3D]:
        """Run one frame and return boxes above score_threshold."""
        import torch  # imported lazily so the module can be imported without torch

        batch = self.preprocess(frame)
        with torch.no_grad():
            out = self.model(return_loss=False, rescale=True, **batch)[0]
        return self.postprocess(out)

    def postprocess(self, out: dict) -> list[Box3D]:
        boxes = out["boxes_3d"].tensor.cpu().numpy()  # (N, 9): x, y, z, l, w, h, yaw, vx, vy
        scores = out["scores_3d"].cpu().numpy()
        labels = out["labels_3d"].cpu().numpy()
        result = []
        for b, s, l in zip(boxes, scores, labels):
            if s < self.score_threshold:
                continue
            # mmdet3d LiDAR boxes use a bottom-centre z; shift up to the geometric centre for ROS.
            result.append(Box3D((float(b[0]), float(b[1]), float(b[2] + b[5] / 2)),
                                (float(b[3]), float(b[4]), float(b[5])),
                                float(b[6]), int(l), float(s)))
        return result
