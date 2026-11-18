"""NumPy-only helpers used by the HPC3 eval scripts (no mmdet3d or GPU needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import hpc_common as hc  # noqa: E402


@pytest.fixture
def pixels(img):
    """Six model-input-style cameras: (6, 3, H, W) float32 in [0, 1]."""
    one = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
    return np.stack([one] * 6)


def test_select_indices_all_and_thinned():
    toks = [f"s{i}" for i in range(10)]
    assert hc.select_indices(toks, None, None, 0) == list(range(10))
    thin = hc.select_indices(toks, None, None, 4)
    assert len(thin) == 4 and thin[0] == 0 and thin[-1] == 9


def test_select_indices_by_scene():
    toks = ["a", "b", "c", "d"]
    s2s = {"a": "night1", "b": "day1", "c": "night1", "d": "day2"}
    assert hc.select_indices(toks, {"night1"}, s2s, 0) == [0, 2]
    assert hc.select_indices(toks, {"nope"}, s2s, 0) == []


def test_none_returns_input(pixels):
    assert hc.corrupt_images(pixels, "none", 3) is pixels


@pytest.mark.parametrize("name", ["fog", "dark", "glare", "blur"])
def test_corrupt_keeps_shape_dtype_and_changes_all_cameras(pixels, name):
    out = hc.corrupt_images(pixels, name, 4)
    assert out.shape == pixels.shape and out.dtype == pixels.dtype
    assert out.min() >= 0 and out.max() <= 1
    for c in range(6):
        assert not np.allclose(out[c], pixels[c])


def test_corrupt_does_not_modify_input(pixels):
    before = pixels.copy()
    hc.corrupt_images(pixels, "fog", 5)
    assert np.array_equal(pixels, before)


def test_drop_only_blacks_out_chosen_cameras(pixels):
    out = hc.corrupt_images(pixels, "drop", 1, drop_cameras=[0, 3])
    assert out[0].max() == 0 and out[3].max() == 0
    for c in (1, 2, 4, 5):
        assert np.array_equal(out[c], pixels[c])


def test_corrupt_subset_of_cameras(pixels):
    out = hc.corrupt_images(pixels, "blur", 5, cameras=[2])
    assert not np.allclose(out[2], pixels[2])
    assert np.array_equal(out[0], pixels[0])


def test_health_scores_track_corruption(pixels):
    clean, _ = hc.camera_health_scores(pixels)
    assert clean == pytest.approx([1.0] * 6)
    dropped, flags = hc.camera_health_scores(hc.corrupt_images(pixels, "drop", 1, drop_cameras=[1]))
    assert dropped[1] == 0.0 and flags[1] == ["dead_camera"]
    assert dropped[0] == pytest.approx(1.0)
