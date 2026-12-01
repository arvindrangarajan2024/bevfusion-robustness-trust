"""Camera identification and fallback logic. No camera needed: probes and Windows names are injected."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import camera_id as cid  # noqa: E402
import live_demo as ld  # noqa: E402

LAPTOP_ONLY = (1280, 720)      # what the built-in webcam delivers when asked for 1920x1080 MJPG
HD = (1920, 1080)


def P(index, delivered):
    return cid.Probe(index, delivered)


def test_emeet_is_the_camera_that_accepts_mjpg_1080():
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 1: P(1, HD), 2: P(2, None)}, ["EMEET SmartCam C960", "Integrated Webcam"])
    assert (sel.laptop, sel.emeet) == (0, 1) and sel.complete


def test_swapped_indices_are_followed():
    sel = cid.classify({0: P(0, HD), 1: P(1, LAPTOP_ONLY)})
    assert (sel.laptop, sel.emeet) == (1, 0)


def test_laptop_only_means_emeet_missing():
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 1: P(1, None)}, ["Integrated Webcam"])
    assert sel.laptop == 0 and sel.emeet is None and not sel.complete
    assert any("EMEET not found" in n for n in sel.notes)


def test_emeet_listed_by_windows_but_blocked_gives_a_fix_hint():
    sel = cid.classify({0: P(0, LAPTOP_ONLY)}, ["EMEET SmartCam C960", "Integrated Webcam"])
    assert sel.emeet is None
    assert any("close the EMEET" in n for n in sel.notes)


def test_nothing_connected():
    sel = cid.classify({i: P(i, None) for i in range(3)}, [])
    assert sel.laptop is None and sel.emeet is None


def test_overrides_win_over_the_probe():
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 1: P(1, HD)}, None, laptop_index=1, emeet_index=0)
    assert (sel.laptop, sel.emeet) == (1, 0)


def test_emeet_override_still_finds_laptop():
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 3: P(3, None)}, None, emeet_index=5)
    assert (sel.laptop, sel.emeet) == (0, 5)


def test_two_hd_cameras_is_flagged_as_a_guess():
    sel = cid.classify({0: P(0, HD), 1: P(1, HD)})
    assert sel.emeet == 1 and sel.laptop == 0
    assert any("guessed" in n for n in sel.notes)


def test_identify_skips_probing_when_both_are_given():
    calls = []
    sel = cid.identify(2, 3, probe=lambda i: calls.append(i) or P(i, None), names_fn=lambda: None)
    assert (sel.laptop, sel.emeet) == (2, 3) and calls == []


def test_identify_probes_every_index_otherwise():
    calls = []
    cid.identify(probe=lambda i: calls.append(i) or P(i, None), names_fn=lambda: None, indices=range(3))
    assert calls == [0, 1, 2]


def test_profile_defaults_when_file_missing(tmp_path):
    prof = cid.load_profile(tmp_path / "nope.json")
    assert prof["roles"]["laptop"]["fourcc"] == "YUY2" and prof["roles"]["emeet"]["fourcc"] == "MJPG"
    assert prof["roles"]["emeet"]["size"] == [1280, 720] and prof["source"] is None


def test_profile_file_overrides_and_indices_are_informational(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"laptop": {"index": 0, "fourcc": "mjpg", "size": [640, 480], "backend": "MSMF"},
                             "emeet": {"index": 1, "size": [1920, 1080]}}))
    prof = cid.load_profile(f)
    assert prof["roles"]["laptop"] == {"fourcc": "MJPG", "size": [640, 480], "backend": "MSMF"}
    assert prof["roles"]["emeet"]["size"] == [1920, 1080] and prof["indices"] == {"laptop": 0, "emeet": 1}


@pytest.mark.parametrize("bad", [{"laptop": {"fourcc": "TOOLONG"}}, {"emeet": {"size": [0, 720]}}])
def test_bad_profile_is_rejected(tmp_path, bad):
    f = tmp_path / "c.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        cid.load_profile(f)


def args_for(**kw):
    a = ld.parse_args(["--auto-cams", "--headless"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def fake_identify(laptop, emeet, notes=()):
    return lambda li, ei: cid.Selection(laptop=laptop, emeet=emeet, notes=list(notes), names=["x"])


def test_build_auto_sources_labels_and_formats(monkeypatch):
    made = []

    class Fake(ld.FrameSource):
        def __init__(self, index, size, backends, fourcc, label):
            self.index, self.size, self.fourcc, self.label = index, size, fourcc, label
            made.append(self)
    monkeypatch.setattr(ld, "CameraSource", lambda i, s, b=None, start=True, fourcc="MJPG", label=None: Fake(i, s, b, fourcc, label))
    srcs = ld.build_auto_sources(args_for(cam_config=str(ROOT / "nonexistent.json")), identify_fn=fake_identify(0, 1))
    assert [s.label for s in srcs] == ["LAPTOP WEBCAM #0", "EMEET C960 #1"]
    assert [(s.fourcc, s.size) for s in srcs] == [("YUY2", (1280, 720)), ("MJPG", (1280, 720))]


def test_missing_emeet_falls_back_to_a_labelled_virtual_source(monkeypatch, capsys):
    monkeypatch.setattr(ld, "CameraSource", lambda i, s, b=None, start=True, fourcc="MJPG", label=None: ld.SceneSource(0))
    srcs = ld.build_auto_sources(args_for(cam_config=str(ROOT / "nonexistent.json")), threaded=False,
                                 identify_fn=fake_identify(0, None))
    assert len(srcs) == 2
    assert srcs[1].label == "VIRTUAL: EMEET C960 NOT FOUND" and ld.is_virtual_label(srcs[1].label)
    assert srcs[1].read() is not None                                   # a working picture source
    assert "EMEET C960 NOT FOUND" in capsys.readouterr().out


def test_nothing_found_gives_two_virtual_sources():
    srcs = ld.build_auto_sources(args_for(), threaded=False, identify_fn=fake_identify(None, None))
    assert [ld.is_virtual_label(s.label) for s in srcs] == [True, True]


def test_virtual_fallback_says_so_on_screen():
    srcs = ld.build_auto_sources(args_for(), threaded=False, identify_fn=fake_identify(None, None))
    cfg_off, cfg_on = ld.load_cfgs()
    state = ld.DemoState(n_cams=2)
    scene = ld.process([s.read() for s in srcs], [s.label for s in srcs], state, cfg_off, cfg_on)
    canvas = ld.render(scene, state, {}, 1.0)
    assert canvas.shape[0] > 0 and scene.cams[1].label.startswith("VIRTUAL")


def test_real_camera_label_is_not_virtual():
    assert not ld.is_virtual_label("LAPTOP WEBCAM #0") and not ld.is_virtual_label("CAM 1")
    assert ld.is_virtual_label("SYNTHETIC SCENE 1") and ld.is_virtual_label("VIDEO clip.mp4")


def test_auto_cams_and_cams_conflict():
    with pytest.raises(SystemExit):
        ld.parse_args(["--auto-cams", "--cams", "0"])


def test_open_camera_tries_requested_format_then_mjpg(monkeypatch):
    seen = []

    class Cap:
        def __init__(self, *a):
            self.fc = None

        def isOpened(self):
            return True

        def set(self, prop, val):
            if prop == ld.cv2.CAP_PROP_FOURCC:
                self.fc = val
                seen.append(val)
            return True

        def read(self):
            return (self.fc == ld.cv2.VideoWriter_fourcc(*"MJPG"), np.zeros((720, 1280, 3), np.uint8))

        def release(self):
            pass
    monkeypatch.setattr(ld.cv2, "VideoCapture", Cap)
    r = ld.open_camera(0, (1280, 720), [("DSHOW", 0)], fourcc="YUY2")
    assert r is not None and r[1] == (1280, 720)
    assert seen[0] == ld.cv2.VideoWriter_fourcc(*"YUY2") and seen[-1] == ld.cv2.VideoWriter_fourcc(*"MJPG")


def test_minus_one_hides_a_camera_so_the_fallback_can_be_tested_with_hardware():
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 1: P(1, HD)}, None, emeet_index=-1)
    assert sel.emeet is None and sel.laptop == 0 and any("hidden" in n for n in sel.notes)
    sel = cid.classify({0: P(0, LAPTOP_ONLY), 1: P(1, HD)}, None, laptop_index=-1)
    assert sel.laptop is None and sel.emeet == 1
