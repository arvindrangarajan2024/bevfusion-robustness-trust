"""Rule-based health and trust scores. Pure NumPy/OpenCV with no ROS imports.

camera_health(img) -> score in [0, 1] plus the rules that fired
scene_trust(...)   -> score in [0, 1] combining camera health and detection consistency

Thresholds come from configs/monitor.yaml (DEFAULTS below mirrors that file).
They are fixed rules, not learned.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULTS = {
    "camera_health": {
        "brightness_low": 40.0,
        "brightness_high": 215.0,
        "sharpness_min": 60.0,
        "contrast_min": 25.0,
        "black_frame_max": 5.0,
    },
    "scene_trust": {
        "w_camera": 0.6,
        "w_detection": 0.4,
        "consistency_window": 5,
        "untrusted_below": 0.5,
    },
}


@dataclass
class CameraHealth:
    score: float
    brightness: float
    sharpness: float
    contrast: float
    flags: list = field(default_factory=list)


def image_stats(img: np.ndarray) -> tuple[float, float, float]:
    """Return (mean brightness, Laplacian-variance sharpness, contrast) on the grey image."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    brightness = float(grey.mean())
    sharpness = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    contrast = float(grey.std())
    return brightness, sharpness, contrast


def camera_health(img: np.ndarray, cfg: dict | None = None) -> CameraHealth:
    """Score one camera frame. Each rule scales the score down smoothly instead of failing hard."""
    c = {**DEFAULTS["camera_health"], **((cfg or {}).get("camera_health", {}))}
    b, s, k = image_stats(img)
    flags = []

    if b <= c["black_frame_max"]:
        return CameraHealth(0.0, b, s, k, ["dead_camera"])

    score = 1.0
    if b < c["brightness_low"]:
        score *= b / c["brightness_low"]
        flags.append("too_dark")
    elif b > c["brightness_high"]:
        score *= max(0.0, (255.0 - b) / (255.0 - c["brightness_high"]))
        flags.append("overexposed")
    if s < c["sharpness_min"]:
        score *= s / c["sharpness_min"]
        flags.append("blurry")
    if k < c["contrast_min"]:
        score *= k / c["contrast_min"]
        flags.append("low_contrast")

    return CameraHealth(float(np.clip(score, 0.0, 1.0)), b, s, k, flags)


class DetectionConsistency:
    """Stability of the detection count over a sliding window.

    Returns 1.0 when the count is steady and drops toward 0 when it swings or collapses
    (both are typical when perception degrades). It needs no ground truth.
    """

    def __init__(self, window: int = 5):
        self.counts: deque[int] = deque(maxlen=window)

    def update(self, n_detections: int) -> float:
        self.counts.append(n_detections)
        if len(self.counts) < 2:
            return 1.0
        arr = np.asarray(self.counts, dtype=np.float32)
        mean = arr.mean()
        if mean < 1e-6:
            return 0.0  # nothing detected for the whole window
        cv = arr.std() / mean  # coefficient of variation
        return float(np.clip(1.0 - cv, 0.0, 1.0))


def scene_trust(camera_scores, detection_consistency: float, cfg: dict | None = None) -> tuple[float, bool]:
    """Combine per-camera health and detection consistency. Returns (trust, is_untrusted)."""
    c = {**DEFAULTS["scene_trust"], **((cfg or {}).get("scene_trust", {}))}
    cam = float(np.mean(camera_scores)) if len(camera_scores) else 0.0
    trust = c["w_camera"] * cam + c["w_detection"] * detection_consistency
    trust = float(np.clip(trust, 0.0, 1.0))
    return trust, trust < c["untrusted_below"]
