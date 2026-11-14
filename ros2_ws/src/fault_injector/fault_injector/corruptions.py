"""Natural image corruptions (nuScenes-C style). Pure NumPy/OpenCV with no ROS imports.

Every function takes a BGR uint8 image of shape (H, W, 3) and returns a new image with
the same shape and dtype. Severity runs from 1 to 5; the parameters per severity
live in configs/corruptions.yaml (DEFAULTS below mirrors that file).
"""
from __future__ import annotations

import cv2
import numpy as np

CORRUPTIONS = ("none", "fog", "dark", "glare", "blur", "drop")

DEFAULTS = {
    "fog": {"strength": [0.15, 0.30, 0.45, 0.60, 0.75]},
    "dark": {"gamma": [1.5, 2.0, 2.5, 3.0, 3.5], "gain": [0.8, 0.65, 0.5, 0.35, 0.25]},
    "glare": {"radius_frac": [0.10, 0.15, 0.20, 0.28, 0.35], "intensity": [0.4, 0.55, 0.7, 0.85, 1.0]},
    "blur": {"kernel": [3, 7, 11, 15, 21]},
}


def _param(params: dict, corruption: str, key: str, severity: int):
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1..5, got {severity}")
    return params.get(corruption, DEFAULTS[corruption])[key][severity - 1]


def fog(img: np.ndarray, severity: int, params: dict | None = None) -> np.ndarray:
    """Blend toward grey haze, stronger toward the top of the frame (distance proxy)."""
    s = _param(params or {}, "fog", "strength", severity)
    h = img.shape[0]
    # Haze weight rises from s/2 at the bottom row to s at the top row.
    ramp = np.linspace(1.0, 0.5, h, dtype=np.float32)[:, None, None] * s
    haze = np.full_like(img, 200, dtype=np.float32)
    out = img.astype(np.float32) * (1 - ramp) + haze * ramp
    return np.clip(out, 0, 255).astype(np.uint8)


def dark(img: np.ndarray, severity: int, params: dict | None = None) -> np.ndarray:
    """Low-light: gamma curve plus gain reduction."""
    p = params or {}
    gamma = _param(p, "dark", "gamma", severity)
    gain = _param(p, "dark", "gain", severity)
    out = np.power(img.astype(np.float32) / 255.0, gamma) * gain * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def glare(img: np.ndarray, severity: int, params: dict | None = None, center=None) -> np.ndarray:
    """Additive bright disc with soft falloff (sun or headlight glare)."""
    p = params or {}
    r_frac = _param(p, "glare", "radius_frac", severity)
    intensity = _param(p, "glare", "intensity", severity)
    h, w = img.shape[:2]
    cx, cy = center if center is not None else (int(w * 0.7), int(h * 0.25))
    radius = r_frac * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 1.5 * intensity
    out = img.astype(np.float32) + mask[..., None] * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, severity: int, params: dict | None = None) -> np.ndarray:
    """Gaussian blur (defocus / motion proxy)."""
    k = int(_param(params or {}, "blur", "kernel", severity))
    k = k if k % 2 == 1 else k + 1
    return cv2.GaussianBlur(img, (k, k), 0)


def drop(img: np.ndarray, severity: int = 1, params: dict | None = None) -> np.ndarray:
    """Dead camera: an all-black frame."""
    return np.zeros_like(img)


_FUNCS = {"fog": fog, "dark": dark, "glare": glare, "blur": blur, "drop": drop}


def apply(img: np.ndarray, corruption: str, severity: int = 3, params: dict | None = None) -> np.ndarray:
    """Apply a named corruption. `none` returns the input unchanged."""
    if corruption == "none":
        return img
    if corruption not in _FUNCS:
        raise ValueError(f"unknown corruption {corruption!r}; choose from {CORRUPTIONS}")
    return _FUNCS[corruption](img, severity, params)
