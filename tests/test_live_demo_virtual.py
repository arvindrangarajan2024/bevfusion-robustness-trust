"""Virtual cameras, scripted scenarios, readability, preflight and failure modes of the live demo (no hardware)."""
import csv
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import live_demo as ld  # noqa: E402


@pytest.fixture
def cfgs():
    return ld.load_cfgs()


def write_clip(path, n=40, size=(160, 90), value=lambda i: 60 + 3 * i):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), value(i), np.uint8))
    w.release()
    return str(path)


class ListSource(ld.FrameSource):
    """Plays a script: each item is a frame, None (no signal), or an Exception/BaseException to raise."""

    def __init__(self, script, label="SCRIPT", repeat_last=True):
        self.script, self.i, self.label, self.repeat_last = list(script), 0, label, repeat_last
        self.closed = False

    def read(self):
        item = self.script[min(self.i, len(self.script) - 1)] if self.repeat_last else (
            self.script[self.i] if self.i < len(self.script) else None)
        self.i += 1
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.closed = True


def run_headless(extra, sources=None, tmp_path=None, log=True):
    argv = ["--headless", "--fps", "60"] + extra
    log_path = str(tmp_path / "log.csv") if (log and tmp_path) else None
    if log_path:
        argv += ["--log", log_path]
    stats = {}
    code = ld.run(ld.parse_args(argv), sources=sources, stats_out=stats)
    rows = list(csv.DictReader(open(log_path))) if log_path else []
    return code, stats, rows


# ------------------------------------------------------------------------------------------ virtual cameras
def test_scene_source_is_moving_deterministic_and_healthy(cfgs):
    a, b = ld.SceneSource(0), ld.SceneSource(0)
    f1, f2 = a.read(), a.read()
    assert f1.shape == (450, 800, 3) and not np.array_equal(f1, f2)          # it moves
    assert np.array_equal(b.read(), f1) and np.array_equal(b.read(), f2)     # same seed, same frames
    assert not np.array_equal(ld.SceneSource(1).read(), f1)                  # different seed, different scene
    h = ld.health.camera_health(ld.to_model_input(f2), cfgs[0])
    assert h.score == 1.0 and h.flags == []                                   # a clean scene is healthy


def test_scene_source_blur_and_dark_behave_like_real_frames(cfgs):
    f = ld.to_model_input(ld.SceneSource(0).read())
    assert "blurry" in ld.health.camera_health(ld.corruptions.apply(f, "blur", 5), cfgs[0]).flags
    assert "too_dark" in ld.health.camera_health(ld.corruptions.apply(f, "dark", 5), cfgs[0]).flags


def test_same_clip_twice_starts_at_a_different_point(tmp_path):
    clip = write_clip(tmp_path / "c.mp4")
    args = ld.parse_args(["--video", clip, "--video", clip])
    a, b = ld.build_sources(args, threaded=False)
    assert not np.array_equal(a.read(), b.read())
    a.close()
    b.close()


def test_image_dir_twice_uses_different_images(tmp_path):
    for i in range(4):
        cv2.imwrite(str(tmp_path / f"i{i}.png"), np.full((50, 80, 3), 40 * i, np.uint8))
    args = ld.parse_args(["--images", str(tmp_path), "--images", str(tmp_path), "--image-hold", "1"])
    a, b = ld.build_sources(args, threaded=False)
    assert not np.array_equal(a.read(), b.read())


def test_mixed_real_and_virtual_sources_keep_order(tmp_path, monkeypatch):
    monkeypatch.setattr(ld, "CameraSource", lambda idx, size: ListSource([None], label=f"CAM {idx}"))
    clip = write_clip(tmp_path / "c.mp4")
    args = ld.parse_args(["--cams", "0", "--video", clip, "--synthetic", "1"])
    srcs = ld.build_sources(args, threaded=False)
    assert [type(s).__name__ for s in srcs] == ["ListSource", "VideoSource", "SceneSource"]
    for s in srcs:
        s.close()
    assert ld.parse_args(["--synthetic"]).synthetic == 2 and ld.parse_args([]).synthetic is None


def test_virtual_sources_are_threaded_like_cameras(tmp_path):
    args = ld.parse_args(["--synthetic", "2"])
    srcs = ld.build_sources(args)
    try:
        assert all(isinstance(s, ld.ThreadedSource) for s in srcs)
        assert all(s.wait_ready(3.0) for s in srcs)
        assert srcs[0].read().shape == (450, 800, 3)
    finally:
        for s in srcs:
            s.close()


# ------------------------------------------------------------------------------------------ scenario
def test_demo_full_scenario_is_valid_and_covers_the_script():
    scn = ld.Scenario.load(str(ROOT / "scenarios" / "demo_full.json"))
    phases = [e["phase"] for e in scn.events if e.get("phase")]
    assert len(phases) == len(set(phases)) and scn.duration == 90
    for needed in ("clean", "dark2", "dark5", "blur5", "fog3_off", "fog5_off", "fog3_on", "fog5_on", "glare5_off",
                   "drop_cam2_off", "cam2_dark5_off", "cam2_dark5_on", "end"):
        assert needed in phases
    import demo_e2e
    assert {name for name, _ in demo_e2e.SHOTS} <= set(phases)


@pytest.mark.parametrize("bad", [
    {}, {"events": "x"}, {"events": [{"t": -1}]}, {"events": [{"t": 1}, {"t": 0}]},
    {"events": [{"t": 0, "key": "dd"}]}, {"events": [{"t": 0, "target": 0}]},
    {"events": [{"t": 0, "severity": 9}]}, {"events": [{"t": 0, "bogus": 1}]},
    {"events": [{"t": 0, "fixes": "yes"}]}, {"events": [], "duration": -3},
])
def test_bad_scenarios_are_rejected_with_a_clear_error(bad):
    with pytest.raises(ValueError):
        ld.Scenario.from_dict(bad)


def test_scenario_events_apply_like_keys():
    scn = ld.Scenario.from_dict({"duration": 10, "events": [
        {"t": 0, "key": "d", "target": 2, "severity": 4, "phase": "a"},
        {"t": 5, "key": "0", "target": "all", "fixes": True, "phase": "b"}]})
    state = ld.DemoState(n_cams=2)
    assert scn.due(-1) == []
    for ev in scn.due(0):
        scn.apply(ev, state)
    assert (state.corruption, state.target, state.severity, scn.phase) == ("dark", 1, 4, "a")
    assert scn.due(4.9) == []
    for ev in scn.due(5):
        scn.apply(ev, state)
    assert (state.corruption, state.target, state.fixes, scn.phase) == ("none", 2, True, "b")
    assert scn.due(99) == []                                                 # each event fires once


def test_scenario_target_beyond_camera_count_is_clamped():
    scn = ld.Scenario.from_dict({"events": [{"t": 0, "key": "x", "target": 2}]})
    state = ld.DemoState(n_cams=1)
    scn.apply(scn.events[0], state)
    assert state.target == 0


def test_headless_scenario_runs_on_a_virtual_clock_with_exact_frames(tmp_path):
    out = tmp_path / "r.mp4"
    code, stats, rows = run_headless(["--synthetic", "2", "--scenario", str(ROOT / "scenarios" / "demo_full.json"),
                                      "--scenario-speed", "30", "--record", str(out), "--fps", "30"], tmp_path=tmp_path)
    assert code == 0 and stats["frames"] == 90                                # 90 s / 30 = 3 s at 30 fps
    assert len({r["phase"] for r in rows}) >= 3 and {r["camera"] for r in rows} == {"SYNTHETIC SCENE 1", "SYNTHETIC SCENE 2"}
    ok, n, _ = ld.verify_video(str(out))
    assert ok and n == 90
    for r in rows:
        if r["phase"] == "dark5":
            assert r["corruption"] == "dark" and r["severity"] == "5"


def test_bad_scenario_file_exits_with_code_2(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"events": [{"t": 0, "key": "dd"}]}))
    assert ld.main(["--synthetic", "1", "--headless", "--scenario", str(p)]) == 2
    assert "error" in capsys.readouterr().out
    assert ld.main(["--synthetic", "1", "--headless", "--scenario", str(tmp_path / "missing.json")]) == 2


# ------------------------------------------------------------------------------------------ readability
def test_plain_words_for_every_rule():
    assert ld.flag_words([]) == "none"
    for rule in ("too_dark", "overexposed", "blurry", "low_contrast", "dead_camera", "glare", "haze"):
        assert ld.FLAG_WORDS[rule] and "_" not in ld.FLAG_WORDS[rule]      # words, not identifiers
    assert ld.flag_words(["blurry", "low_contrast"]).startswith("blurry")


def test_gauge_marks_the_half_line_and_banner_text_is_not_clipped(cfgs):
    img = ld.SceneSource(0).read()
    state = ld.DemoState(n_cams=2)
    canvas = ld.render(ld.process([img, img], ["a", "b"], state, *cfgs), state, {}, 1.0)
    # white 3 px line at 0.5 on a gauge that spans 0.4..1.0 -> one sixth of the way along
    x = 14 + int((704 - 28) * (0.5 - 0.4) / 0.6)
    assert (canvas[43:76, x - 1:x + 2] == 255).all(axis=2).any()
    assert canvas.shape == (132 + 2 * 256 + 84, 704, 3)


@pytest.mark.parametrize("screen,n", [((1280, 720), 2), ((1920, 1080), 2), ((1366, 768), 2), ((1280, 720), 1)])
def test_auto_scale_fits_the_screen(screen, n):
    s = ld.auto_scale(n, screen)
    h = int((ld.BASE_BANNER + 256 * n + ld.BASE_FOOT) * s)
    assert h <= screen[1] * 0.92 and int(704 * s) <= screen[0] and s >= 0.6


@pytest.mark.parametrize("scale", [0.6, 0.9, 1.0, 1.35, 1.6])
def test_render_fits_at_every_scale_and_state(scale, cfgs):
    img = ld.SceneSource(0).read()
    for corruption in ("none", "fog", "drop"):
        for show_help in (False, True):
            state = ld.DemoState(n_cams=2, corruption=corruption, show_help=show_help)
            scene = ld.process([img, None], ["VIDEO a_very_long_clip_name_for_a_camera_label.mp4", "CAM 1"], state, *cfgs)
            c = ld.render(scene, state, {"fps": 29.9, "recording": True, "rec_s": 123, "scenario": "demo_full 34/90s fog5_off"},
                          scale)
            assert c.shape[1] == int(round(704 * scale)) and c.dtype == np.uint8


def test_help_overlay_has_the_banner_note():
    assert any("banner flips only at very low health" in ln for ln in ld.HELP_LINES)


def test_fit_text_shrinks_instead_of_clipping():
    canvas = np.zeros((60, 300, 3), np.uint8)
    ld.fit_text(canvas, "a very long line of text that cannot possibly fit in this small image", (4, 40), 292, 1.0)
    cols = np.where(canvas.any(axis=(0, 2)))[0]
    assert cols.min() >= 0 and cols.max() <= 299 and ld.text_width("a very long line of text that cannot", 1.0, 2) > 292


# ------------------------------------------------------------------------------------------ preflight
def test_preflight_reports_ready_without_cameras(monkeypatch, capsys):
    monkeypatch.setattr(ld, "list_cams", lambda size: [(i, f"index {i}: not available") for i in range(6)])
    monkeypatch.setattr(ld, "_test_recording", lambda codec, seconds=3.0, fps=30.0: (True, 88, 90, codec))
    assert ld.preflight(ld.parse_args([])) == 0
    out = capsys.readouterr().out
    assert "READY" in out and "NOT READY" not in out and "[PASS] python" in out and "monitor time per frame" in out


def test_preflight_fails_with_a_fix_for_a_missing_camera_and_bad_recording(monkeypatch, capsys):
    monkeypatch.setattr(ld, "list_cams", lambda size: [(i, f"index {i}: not available") for i in range(6)])
    monkeypatch.setattr(ld, "open_camera", lambda *a, **k: None)
    monkeypatch.setattr(ld, "_test_recording", lambda codec, seconds=3.0, fps=30.0: (False, 0, 90, codec))
    assert ld.preflight(ld.parse_args(["--cams", "1"])) == 1
    out = capsys.readouterr().out
    assert "NOT READY" in out and "camera 1 opens" in out and "fix:" in out and "test recording" in out


def test_preflight_camera_fallback_is_reported(monkeypatch, capsys):
    class Cap:
        def release(self):
            pass
    monkeypatch.setattr(ld, "list_cams", lambda size: [(0, "index 0: OPEN 640x480 (DSHOW)")])
    monkeypatch.setattr(ld, "open_camera", lambda *a, **k: (Cap(), (640, 480), "DSHOW"))
    monkeypatch.setattr(ld, "_test_recording", lambda codec, seconds=3.0, fps=30.0: (True, 90, 90, codec))
    assert ld.preflight(ld.parse_args(["--cams", "0"])) == 0
    assert "fell back" in capsys.readouterr().out


@pytest.mark.parametrize("codec", ["mp4v", "mjpg"])
def test_preflight_recording_roundtrip_is_real(codec):
    ok, n, want, used = ld._test_recording(codec, seconds=1.0)
    assert ok and n >= 0.8 * want * 1.0 and used in ("mp4v", "MJPG")


# ------------------------------------------------------------------------------------------ failure modes
def test_source_that_ends_mid_run_becomes_dead_camera_then_exits_cleanly(tmp_path):
    frame = ld.SceneSource(0).read()
    ends = ListSource([frame] * 10 + [None], label="ENDS")
    code, stats, rows = run_headless(["--max-frames", "30", "--record", str(tmp_path / "o.mp4")],
                                     sources=[ends, ld.SceneSource(1)], tmp_path=tmp_path)
    assert code == 0 and stats["frames"] == 30
    mine = [r for r in rows if r["camera"] == "ENDS"]
    assert mine[5]["corruption"] == "real" and mine[-1]["corruption"] == "no_signal"
    assert mine[-1]["rules_fired"] == "dead_camera"
    assert ld.verify_video(stats["saved"][0])[0]


def test_source_that_raises_is_treated_as_no_signal(tmp_path):
    bad = ListSource([RuntimeError("device exploded")], label="BAD")
    code, stats, rows = run_headless(["--max-frames", "10"], sources=[bad, ld.SceneSource(1)], tmp_path=tmp_path)
    assert code == 0 and all(r["rules_fired"] == "dead_camera" for r in rows if r["camera"] == "BAD")


def test_frames_with_odd_shapes_and_resolution_changes_do_not_crash(tmp_path):
    base = ld.SceneSource(0).read()
    odd = [base, cv2.resize(base, (1280, 720)), cv2.resize(base, (320, 180)), cv2.cvtColor(base, cv2.COLOR_BGR2GRAY),
           cv2.cvtColor(base, cv2.COLOR_BGR2BGRA), np.zeros((0, 0, 3), np.uint8), np.zeros((50, 50, 3), np.float32), base]
    code, stats, rows = run_headless(["--max-frames", "16"], sources=[ListSource(odd, repeat_last=True)], tmp_path=tmp_path)
    assert code == 0 and stats["frames"] == 16 and len(rows) == 16
    assert all(0.0 <= float(r["health"]) <= 1.0 for r in rows)


def test_one_camera_only_works_with_a_scenario_that_targets_camera_two(tmp_path):
    scn = tmp_path / "s.json"
    scn.write_text(json.dumps({"duration": 1, "events": [{"t": 0, "key": "d", "target": 2, "severity": 5, "phase": "x"}]}))
    code, stats, rows = run_headless(["--scenario", str(scn), "--synthetic", "1"], tmp_path=tmp_path)
    assert code == 0 and stats["frames"] == 60 and all(r["corruption"] == "dark" for r in rows)   # 1 s at 60 fps


def test_invalid_camera_index_shows_no_signal_and_exits_cleanly(tmp_path):
    log = tmp_path / "l.csv"
    t0 = time.time()
    code = ld.main(["--cams", "99", "--headless", "--max-frames", "10", "--log", str(log)])
    rows = list(csv.DictReader(open(log)))
    assert code == 0 and len(rows) == 10 and all(r["rules_fired"] == "dead_camera" for r in rows)
    assert time.time() - t0 < 15


def test_non_numeric_camera_index_is_an_argument_error():
    with pytest.raises(SystemExit) as e:
        ld.parse_args(["--cams", "abc"])
    assert e.value.code == 2


def test_very_slow_source_never_blocks_the_loop(monkeypatch):
    monkeypatch.setattr(ld, "STALE_S", 0.3)
    frame = ld.SceneSource(0).read()

    class Slow(ld.FrameSource):
        label = "SLOW"

        def read(self):
            time.sleep(1.0)
            return frame
    src = ld.ThreadedSource(Slow(), fps=30)
    try:
        t0 = time.perf_counter()
        assert [src.read() for _ in range(5)] == [None] * 5                   # nothing yet: NO SIGNAL, instantly
        assert time.perf_counter() - t0 < 0.5
        assert src.wait_ready(3.0)
    finally:
        src.close()


def test_source_that_drops_and_reconnects_recovers(monkeypatch):
    monkeypatch.setattr(ld, "STALE_S", 0.3)
    frame = ld.SceneSource(0).read()

    class Flaky(ld.FrameSource):
        label = "FLAKY"

        def __init__(self):
            self.t0 = time.time()

        def read(self):
            age = time.time() - self.t0
            return None if 0.8 < age < 2.0 else frame
    src = ld.ThreadedSource(Flaky(), fps=60)
    seen = []
    try:
        end = time.time() + 4.0
        while time.time() < end:
            seen.append(src.read() is not None)
            time.sleep(0.05)
    finally:
        src.close()
    s = "".join("1" if x else "0" for x in seen)
    assert s.startswith("1") and "0" in s and s.rstrip("0").endswith("1") and s.index("0") < s.rindex("1")
    assert s[-1] == "1"                                                      # live again at the end


@pytest.mark.parametrize("codec,ext", [("mp4v", "mp4"), ("mjpg", "avi")])
def test_ctrl_c_during_recording_finalizes_the_file(tmp_path, codec, ext):
    frame = ld.SceneSource(0).read()
    src = ListSource([frame] * 25 + [KeyboardInterrupt()], label="CTRLC")
    out = tmp_path / f"o.{ext}"
    code, stats, _ = run_headless(["--max-frames", "500", "--record", str(out), "--codec", codec], sources=[src], log=False)
    assert code == 0 and stats["frames"] == 25 and src.closed
    ok, n, _ = ld.verify_video(stats["saved"][0])
    assert ok and n >= 25


@pytest.mark.skipif(sys.platform != "win32", reason="CTRL_BREAK_EVENT is Windows only")
@pytest.mark.parametrize("codec,ext", [("mp4v", "mp4"), ("mjpg", "avi")])
def test_signal_to_a_running_process_finalizes_the_recording(tmp_path, codec, ext):
    out = tmp_path / f"live.{ext}"
    proc = subprocess.Popen([sys.executable, str(ROOT / "tools" / "live_demo.py"), "--synthetic", "2", "--headless",
                             "--record", str(out), "--codec", codec], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(4.0)
    proc.send_signal(signal.CTRL_BREAK_EVENT)
    output, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, output
    ok, n, _ = ld.verify_video(str(out))
    assert ok and n >= 30 and "saved" in output


def test_window_close_ends_the_run(tmp_path, monkeypatch):
    """Uses a real window; skipped when this machine cannot show one."""
    try:
        cv2.imshow("probe", np.zeros((10, 10, 3), np.uint8))
        cv2.waitKey(1)
        cv2.destroyWindow("probe")
    except cv2.error:
        pytest.skip("no GUI available")
    frame = ld.SceneSource(0).read()
    calls = {"n": 0}
    real_wait = cv2.waitKey

    def wait_and_close(delay=1):                       # the user clicks the window's X on the 15th frame
        calls["n"] += 1
        if calls["n"] == 15:
            cv2.destroyWindow(ld.WINDOW)
        return real_wait(delay)
    monkeypatch.setattr(ld.cv2, "waitKey", wait_and_close)
    out = tmp_path / "w.mp4"
    stats = {}
    code = ld.run(ld.parse_args(["--fps", "60", "--max-frames", "400", "--record", str(out), "--screen", "1280x720"]),
                  sources=[ListSource([frame])], stats_out=stats)
    assert code == 0 and 14 <= stats["frames"] < 60 and ld.verify_video(str(out))[0]


def test_wrap_text_uses_two_lines_instead_of_shrinking_to_unreadable():
    canvas = np.zeros((120, 400, 3), np.uint8)
    ld.wrap_text(canvas, "Rules fired: too dark, blurry, low contrast, haze, glare (blown-out)", (6, 30), 388, 0.8, 40)
    rows = np.where(canvas.any(axis=(1, 2)))[0]
    assert rows.max() > 45                                    # a second line was used
    assert np.where(canvas.any(axis=(0, 2)))[0].max() < 399   # and nothing runs off the right edge


def test_long_camera_label_is_truncated(cfgs):
    img = ld.SceneSource(0).read()
    state = ld.DemoState(n_cams=1)
    scene = ld.process([img], ["VIDEO " + "x" * 80], state, *cfgs)
    assert ld.render(scene, state, {}, 1.0).shape[1] == 704


def test_rec_timer_follows_the_clock_it_is_given(tmp_path):
    rec = ld.Recorder(str(tmp_path / "t.mp4"), (160, 90), 30.0)
    frame = np.zeros((90, 160, 3), np.uint8)
    rec.write(frame, 5.0)
    rec.write(frame, 6.0)
    assert rec.elapsed(6.0) == 1.0 and rec.elapsed(5.0) == 0.0
    rec.close()
