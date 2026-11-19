"""Slide-9 fixes: glare rule, haze (contrast) rule, worst-camera cap, calibration tool. All OFF by default."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from fault_injector import corruptions
from trust_monitor import health

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import calibrate_monitor  # noqa: E402

FIXES = {
    "camera_health": {"glare": {"enabled": True}, "haze": {"enabled": True}},
    "scene_trust": {"worst_camera_cap": {"enabled": True, "margin": 0.3}},
}


def test_fixes_are_off_by_default(img):
    assert health.camera_health(corruptions.apply(img, "glare", 5)).score == pytest.approx(1.0)
    assert health.scene_trust([0.0, 1.0, 1.0], 1.0)[0] == pytest.approx(0.8)


def test_clean_frame_unaffected_by_fixes(img):
    h = health.camera_health(img, FIXES)
    assert h.score == pytest.approx(1.0) and h.flags == []


def test_glare_rule_catches_glare(img):
    h = health.camera_health(corruptions.apply(img, "glare", 5), FIXES)
    assert "glare" in h.flags and h.score < 0.2


def test_glare_penalty_grows_with_severity(img):
    s = [health.camera_health(corruptions.apply(img, "glare", k), FIXES).score for k in range(1, 6)]
    assert all(a >= b for a, b in zip(s, s[1:])) and s[-1] < s[0]


def test_haze_rule_lowers_fog_score(img):
    fog5 = corruptions.apply(img, "fog", 5)
    assert health.camera_health(fog5).score == pytest.approx(0.8588, abs=1e-3)
    h = health.camera_health(fog5, FIXES)
    assert "haze" in h.flags and h.score < 0.5


def test_partial_config_keeps_other_rule_defaults(img):
    cfg = {"camera_health": {"glare": {"enabled": True}}}  # haze not mentioned: stays off
    assert "haze" not in health.camera_health(corruptions.apply(img, "fog", 5), cfg).flags


def test_worst_camera_cap():
    trust, untrusted = health.scene_trust([0.0, 1.0, 1.0], 1.0, FIXES)
    assert trust == pytest.approx(0.3) and untrusted
    # cap not binding when every camera is healthy
    assert health.scene_trust([1.0, 1.0, 1.0], 1.0, FIXES)[0] == pytest.approx(1.0)
    tight = {"scene_trust": {"worst_camera_cap": {"enabled": True, "margin": 0.1}}}
    assert health.scene_trust([0.2, 1.0, 1.0], 1.0, tight)[0] == pytest.approx(0.3)


def test_calibration_uses_fit_scenes_only(tmp_path, img):
    # 4 scenes: scenes 1-3 clean, scene 4 (held out) is foggy. Thresholds must come from 1-3.
    for i in range(1, 5):
        d = tmp_path / f"scene-{i:04d}"
        d.mkdir()
        for j in range(3):
            f = img if i < 4 else corruptions.apply(img, "fog", 5)
            cv2.imwrite(str(d / f"{j}.png"), np.roll(f, j * 7, axis=1))
    cfg, rep = calibrate_monitor.calibrate(tmp_path, holdout_every=4)
    assert rep["heldout_scenes"] == ["scene-0004"] and len(rep["fit_scenes"]) == 3
    assert cfg["camera_health"]["haze"]["contrast_ok"] == pytest.approx(46.1, abs=1.5)
    assert rep["heldout_clean_flagged_haze"] == 1.0  # held-out foggy scene gets flagged
    # calibrated config is accepted by the monitor
    assert "haze" in health.camera_health(corruptions.apply(img, "fog", 5), cfg).flags
