import pytest

from fault_injector import corruptions
from trust_monitor import health


def test_clean_frame_is_healthy(img):
    h = health.camera_health(img)
    assert h.score == pytest.approx(1.0) and h.flags == []


def test_dead_camera_scores_zero(img):
    h = health.camera_health(corruptions.drop(img))
    assert h.score == 0.0 and h.flags == ["dead_camera"]


@pytest.mark.parametrize("name,flag", [("dark", "too_dark"), ("blur", "blurry"), ("fog", "low_contrast")])
def test_severe_corruption_is_flagged(img, name, flag):
    h = health.camera_health(corruptions.apply(img, name, 5))
    assert flag in h.flags and h.score < 1.0
    # NOTE: severity-5 fog only drops health to ~0.86 with the starting thresholds.
    # Tighten contrast_min in configs/monitor.yaml during calibration (Week 5/6).


@pytest.mark.parametrize("name", ["dark", "blur", "fog"])
def test_health_falls_with_severity(img, name):
    scores = [health.camera_health(corruptions.apply(img, name, s)).score for s in range(1, 6)]
    assert all(x >= y for x, y in zip(scores, scores[1:]))
    assert scores[-1] < scores[0]


def test_detection_consistency():
    dc = health.DetectionConsistency(window=5)
    for _ in range(5):
        steady = dc.update(20)
    assert steady == pytest.approx(1.0)

    dc = health.DetectionConsistency(window=5)
    for n in [20, 2, 25, 0, 18]:
        jumpy = dc.update(n)
    assert jumpy < 0.5

    dc = health.DetectionConsistency(window=3)
    for _ in range(3):
        empty = dc.update(0)
    assert empty == 0.0


def test_scene_trust():
    trust, untrusted = health.scene_trust([1.0] * 6, 1.0)
    assert trust == pytest.approx(1.0) and not untrusted
    trust, untrusted = health.scene_trust([0.0] * 6, 0.5)
    assert trust == pytest.approx(0.2) and untrusted


def test_config_overrides_defaults(img):
    strict = {"camera_health": {"sharpness_min": 1e9}}
    assert "blurry" in health.camera_health(img, strict).flags
