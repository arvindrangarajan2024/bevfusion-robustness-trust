"""Real-frame tooling, tested on small synthetic stand-in frames (no nuScenes data needed)."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import extract_frames  # noqa: E402
import monitor_cost  # noqa: E402
import monitor_frames as mf  # noqa: E402


@pytest.fixture
def frames_dir(tmp_path, img):
    rows = []
    for i, tag in enumerate(["day", "day", "night", "rain"]):
        name = f"scene-000{i}_{tag}_000_tok{i}.jpg"
        cv2.imwrite(str(tmp_path / name), np.roll(img, i * 11, axis=1))
        rows.append(dict(filename=name, scene=f"scene-000{i}", condition=tag, sample_token=f"tok{i}"))
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_tag_condition():
    assert extract_frames.tag_condition("Night, after rain, many peds") == "rain"
    assert extract_frames.tag_condition("Night, big street") == "night"
    assert extract_frames.tag_condition("Parked truck, construction") == "day"


def test_evaluate_rows_cover_every_frame_corruption_config(frames_dir):
    rows = mf.evaluate(frames_dir, {"all_off": (False, False, False), "all_on": (True, True, True)})
    assert len(rows) == 4 * len(mf.CORRUPTIONS) * 2
    assert all(0.0 <= r["camera_health"] <= 1.0 and 0.0 <= r["scene_trust"] <= 1.0 for r in rows)


def test_summary_groups_and_clean_false_alarm_field(frames_dir):
    s = mf.summarize(mf.evaluate(frames_dir, {"all_off": (False, False, False)}))
    clean_all = next(r for r in s if r["corruption"] == "clean" and r["group"] == "all")
    assert clean_all["n_frames"] == 4 and float(clean_all["pct_untrusted"]) == 0.0
    assert {r["group"] for r in s} == {"all", "day", "night", "rain"}
    assert next(r for r in s if r["corruption"] == "clean" and r["group"] == "day")["n_frames"] == 2


def test_all_off_on_real_style_frames_matches_default_monitor(frames_dir, img):
    from trust_monitor import health
    rows = mf.evaluate(frames_dir, {"all_off": (False, False, False)}, limit=1)
    clean = next(r for r in rows if r["corruption"] == "clean")
    assert clean["camera_health"] == health.camera_health(np.roll(img, 0, axis=1)).score


def test_fixes_change_glare_frames_not_clean(frames_dir):
    rows = mf.evaluate(frames_dir, {"all_off": (False, False, False), "glare_alone": (True, False, False)})
    by = {(r["filename"], r["corruption"], r["config"]): r for r in rows}
    for fn in {r["filename"] for r in rows}:
        assert by[(fn, "clean", "glare_alone")]["camera_health"] == by[(fn, "clean", "all_off")]["camera_health"]
        assert by[(fn, "glare", "glare_alone")]["camera_health"] < by[(fn, "glare", "all_off")]["camera_health"]


def test_cost_runs_on_supplied_frame(img):
    rows = monitor_cost.measure(runs=3, warmup=1, base=img, sizes=[(450, 800), (256, 704)])
    assert len(rows) == 4 and all(float(r["median_ms"]) > 0 for r in rows)
