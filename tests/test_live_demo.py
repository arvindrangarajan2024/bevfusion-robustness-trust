"""Live demo logic, tested without a camera or a display."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import live_demo as ld  # noqa: E402
import monitor_baseline as mb  # noqa: E402


@pytest.fixture
def cfgs():
    return ld.load_cfgs()


def k(ch):
    return ord(ch)


# ---- shared core ------------------------------------------------------------------------------------
def test_live_demo_uses_the_shared_modules():
    assert ld.corruptions is mb.corruptions and ld.health is mb.health


def test_same_output_as_monitor_baseline_on_same_frame(img, cfgs):
    cfg_off, _ = cfgs
    base = {r["condition"]: r for r in mb.run(cfg_off)}
    for cond in ("dark", "blur", "fog", "glare"):
        _, h = ld.score_frame(img, cond, mb.SEVERITY, cfg_off)
        assert f"{h.score:.4f}" == base[cond]["camera_health"]
        assert "|".join(h.flags) == base[cond]["flags"]
    _, h = ld.score_frame(img, "none", 1, cfg_off)
    assert f"{h.score:.4f}" == base["clean"]["camera_health"]


def test_fixes_off_matches_defaults_and_on_uses_fix_config(img, cfgs):
    cfg_off, cfg_on = cfgs
    assert ld.health.camera_health(img, cfg_off).score == ld.health.camera_health(img).score
    assert cfg_on["camera_health"]["glare"]["enabled"] and cfg_on["scene_trust"]["worst_camera_cap"]["enabled"]
    assert not ld.health.DEFAULTS["camera_health"]["glare"]["enabled"]       # defaults untouched


# ---- keys ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ch,name", [("d", "dark"), ("b", "blur"), ("f", "fog"), ("g", "glare"), ("x", "drop"),
                                     ("0", "none")])
def test_key_to_corruption_mapping(ch, name):
    s = ld.DemoState(n_cams=2, corruption="fog" if name != "fog" else "dark")
    ld.handle_key(s, k(ch))
    assert s.corruption == name and not s.fixes


def test_severity_clamped_tab_fixes_help_and_actions():
    s = ld.DemoState(n_cams=2, severity=5)
    ld.handle_key(s, k("+"))
    assert s.severity == 5
    for _ in range(6):
        ld.handle_key(s, k("-"))
    assert s.severity == 1
    assert [ld.handle_key(s, 9) or s.target for _ in range(3)] == [1, 2, 0]      # cam 0 -> cam 1 -> ALL -> cam 0
    ld.handle_key(s, k("F"))
    assert s.fixes is True and s.corruption == "none"                              # capital F is fixes, not fog
    ld.handle_key(s, k("h"))
    assert s.show_help
    assert ld.handle_key(s, k("r")) == "record" and ld.handle_key(s, k("s")) == "screenshot"
    assert ld.handle_key(s, k("q")) == "quit" and ld.handle_key(s, 27) == "quit"
    assert ld.handle_key(s, -1) is None and ld.handle_key(s, k("z")) is None


def test_single_camera_tab_stays_on_camera_zero():
    s = ld.DemoState(n_cams=1)
    ld.handle_key(s, 9)
    assert s.target == 0


# ---- sources ------------------------------------------------------------------------------------------
def test_source_abstraction_synthetic_images_and_video(tmp_path, img):
    syn = ld.SyntheticSource(0)
    a, b = syn.read(), syn.read()
    assert a.shape == (450, 800, 3) and not np.array_equal(a, b)

    for i in range(2):
        cv2.imwrite(str(tmp_path / f"im{i}.png"), np.roll(img, i * 40, axis=1))
    src = ld.ImageDirSource(str(tmp_path), hold=2)
    first = [src.read() for _ in range(4)]
    assert np.array_equal(first[0], first[1]) and not np.array_equal(first[1], first[2])

    vid = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 90))
    for i in range(5):
        w.write(np.full((90, 160, 3), i * 40, np.uint8))
    w.release()
    vs = ld.VideoSource(str(vid))
    assert all(vs.read() is not None for _ in range(12))                         # loops past the end
    vs.close()


def test_missing_video_or_images_is_no_signal_not_a_crash(tmp_path):
    assert ld.VideoSource(str(tmp_path / "nope.mp4")).read() is None
    assert ld.ImageDirSource(str(tmp_path)).read() is None


def test_unopenable_camera_reports_no_signal_without_crashing():
    cam = ld.CameraSource(99, backends=[("ANY", cv2.CAP_ANY)])
    try:
        assert cam.read() is None
        assert cam.wait_ready(timeout=0.3) is False
    finally:
        cam.close()


# ---- processing / NO SIGNAL -----------------------------------------------------------------------------
def test_frames_are_resized_to_model_input(img):
    assert ld.to_model_input(img).shape == (256, 704, 3)


def test_no_signal_is_a_dead_camera_and_drags_scene_trust(img, cfgs):
    s = ld.DemoState(n_cams=2)
    both = ld.process([img, img], ["a", "b"], s, *cfgs)
    one_lost = ld.process([img, None], ["a", "b"], s, *cfgs)
    assert one_lost.cams[1].flags == ["dead_camera"] and one_lost.cams[1].score == 0.0
    assert not one_lost.cams[1].signal and one_lost.cams[0].signal
    assert one_lost.trust < both.trust
    assert ld.process([None, None], ["a", "b"], s, *cfgs).untrusted


def test_corruption_only_hits_the_selected_camera(img, cfgs):
    s = ld.DemoState(n_cams=2, corruption="dark", severity=5, target=1)
    r = ld.process([img, img], ["a", "b"], s, *cfgs)
    assert r.cams[0].applied is None and r.cams[1].applied == "dark"
    assert r.cams[1].score < r.cams[0].score
    s.target = 2                                                                  # ALL
    r = ld.process([img, img], ["a", "b"], s, *cfgs)
    assert [c.applied for c in r.cams] == ["dark", "dark"]


def test_drop_triggers_dead_camera_rule(img, cfgs):
    s = ld.DemoState(n_cams=1, corruption="drop", target=0)
    assert ld.process([img], ["a"], s, *cfgs).cams[0].flags == ["dead_camera"]


def test_worst_camera_cap_only_with_fixes_on(img, cfgs):
    s = ld.DemoState(n_cams=2, corruption="drop", target=1)
    off = ld.process([img, img], ["a", "b"], s, *cfgs)
    s.fixes = True
    on = ld.process([img, img], ["a", "b"], s, *cfgs)
    assert on.trust <= off.trust


# ---- overlay / recording ----------------------------------------------------------------------------------
def test_overlay_renders_to_array_with_constant_size(img, cfgs):
    s = ld.DemoState(n_cams=2, corruption="fog", severity=4)
    sizes = set()
    for help_on in (False, True):
        s.show_help = help_on
        canvas = ld.render(ld.process([img, None], ["a", "b"], s, *cfgs), s, {"fps": 30, "recording": True})
        sizes.add(canvas.shape)
        assert canvas.dtype == np.uint8
    assert len(sizes) == 1
    plain = ld.render(ld.process([img, img], ["a", "b"], ld.DemoState(n_cams=2), *cfgs), ld.DemoState(n_cams=2), {})
    assert plain.shape == next(iter(sizes))


def test_recording_roundtrip(tmp_path, img, cfgs):
    s = ld.DemoState(n_cams=1)
    canvas = ld.render(ld.process([img], ["a"], s, *cfgs), s, {})
    rec = ld.Recorder(str(tmp_path / "out.mp4"), (canvas.shape[1], canvas.shape[0]), 30.0)
    for i in range(20):
        rec.write(canvas, 10.0 + i / 30.0)
    path = rec.close()
    ok, n, size = ld.verify_video(path)
    assert ok and n >= 20 and size == (canvas.shape[1], canvas.shape[0])


def test_recorder_repeats_frames_when_loop_is_slow(tmp_path):
    frame = np.zeros((90, 160, 3), np.uint8)
    rec = ld.Recorder(str(tmp_path / "slow.mp4"), (160, 90), 30.0)
    rec.write(frame, 0.0)
    rec.write(frame, 0.1)                   # 100 ms later = 3 frames due at 30 fps
    assert rec.written >= 3
    rec.close()


def test_recording_manager_start_stop_and_second_file(tmp_path):
    m = ld.RecordingManager(str(tmp_path / "d.mp4"), (160, 90), 30.0, "mp4v")
    frame = np.zeros((90, 160, 3), np.uint8)
    for _ in range(2):
        m.start()
        for i in range(10):
            m.rec.write(frame, i / 30.0)
        m.stop()
    assert len(m.saved) == 2 and m.saved[0] != m.saved[1] and all(Path(p).exists() for p in m.saved)


def test_log_writes_one_row_per_camera(tmp_path, img, cfgs):
    s = ld.DemoState(n_cams=2, corruption="blur", severity=2, target=0)
    log = ld.DemoLog(str(tmp_path / "log.csv"))
    log.write(0, ld.process([img, img], ["a", "b"], s, *cfgs), s)
    log.close()
    lines = (tmp_path / "log.csv").read_text().strip().splitlines()
    assert len(lines) == 3 and lines[1].split(",")[3] == "blur" and lines[2].split(",")[3] == "real"


def test_selftest_passes():
    assert ld.selftest() == 0


def test_headless_video_run_records_and_exits_zero(tmp_path):
    clip = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for i in range(30):
        w.write(np.full((180, 320, 3), 60 + i, np.uint8))
    w.release()
    out = tmp_path / "run.mp4"
    code = ld.main(["--video", str(clip), "--headless", "--max-frames", "20", "--record", str(out), "--fps", "60"])
    assert code == 0 and ld.verify_video(str(out))[0]
