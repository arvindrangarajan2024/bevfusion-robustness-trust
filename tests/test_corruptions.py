import numpy as np
import pytest

from fault_injector import corruptions
from trust_monitor.health import image_stats


@pytest.mark.parametrize("name", [c for c in corruptions.CORRUPTIONS if c != "none"])
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_shape_and_dtype_preserved(img, name, severity):
    out = corruptions.apply(img, name, severity)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_none_is_identity(img):
    assert corruptions.apply(img, "none") is img


def test_drop_is_black(img):
    assert corruptions.apply(img, "drop").max() == 0


def test_dark_reduces_brightness_monotonically(img):
    b = [image_stats(corruptions.dark(img, s))[0] for s in range(1, 6)]
    assert b[0] < image_stats(img)[0]
    assert all(x > y for x, y in zip(b, b[1:]))


def test_blur_reduces_sharpness_monotonically(img):
    s = [image_stats(corruptions.blur(img, k))[1] for k in range(1, 6)]
    assert s[0] < image_stats(img)[1]
    assert all(x > y for x, y in zip(s, s[1:]))


def test_fog_reduces_contrast_monotonically(img):
    c = [image_stats(corruptions.fog(img, s))[2] for s in range(1, 6)]
    assert c[0] < image_stats(img)[2]
    assert all(x > y for x, y in zip(c, c[1:]))


def test_glare_brightens(img):
    assert image_stats(corruptions.glare(img, 5))[0] > image_stats(img)[0]


def test_bad_inputs(img):
    with pytest.raises(ValueError):
        corruptions.apply(img, "snow")
    with pytest.raises(ValueError):
        corruptions.apply(img, "fog", severity=6)
