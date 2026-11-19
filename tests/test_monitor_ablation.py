"""Ablation and cost tools: each fix alone, all-off equals the baseline, timing runs. Synthetic frame only."""
import csv
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import monitor_ablation as ab  # noqa: E402
import monitor_baseline as base  # noqa: E402
import monitor_cost  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return {(r["condition"], r["config"]): r for r in ab.run()}


def changed(table, cfg, field):
    """Conditions where `field` differs between all_off and `cfg`."""
    return {c for c in ab.CONDITIONS if table[(c, cfg)][field] != table[(c, "all_off")][field]}


def test_glare_alone_changes_only_glare(table):
    assert changed(table, "glare_alone", "camera_health") == {"glare"}
    assert changed(table, "glare_alone", "scene_trust") == {"glare"}


def test_haze_alone_changes_only_dark_and_fog(table):
    # the contrast rule also fires on the dark frame (low contrast); it does not touch blur, glare or dead camera
    assert changed(table, "haze_alone", "camera_health") == {"dark", "fog"}
    assert changed(table, "haze_alone", "scene_trust") == {"dark", "fog"}


def test_cap_alone_never_changes_camera_health(table):
    for f in ("camera_health", "mean_camera_health"):
        assert changed(table, "cap_alone", f) == set()
    # scene trust drops only where some camera is bad but the mean hides it (dark, blur, dead cam), not fog or glare
    assert changed(table, "cap_alone", "scene_trust") == {"dark", "blur", "1_cam_dead"}


def test_cap_alone_flags_dead_camera_untrusted(table):
    assert table[("1_cam_dead", "all_off")]["untrusted"] == "no"
    assert table[("1_cam_dead", "cap_alone")]["untrusted"] == "yes"


def test_all_on_equals_monitor_fixes_yaml():
    import yaml
    assert ab.build_config(True, True, True) == yaml.safe_load(open(base.ROOT / "configs" / "monitor_fixes.yaml"))


def test_all_off_reproduces_baseline_exactly(table):
    off = ab.build_config(False, False, False)
    for a, b in zip(base.run(off), base.run(None)):
        assert a == b
    committed = {r["condition"]: r for r in csv.DictReader(open(base.ROOT / "results" / "tables" / "monitor_baseline.csv"))}
    for r in base.run(None):
        c = committed[r["condition"]]
        assert (r["camera_health"], r["mean_camera_health_3cam"], r["scene_trust_3cam"]) == (
            c["camera_health"], c["mean_camera_health_3cam"], c["scene_trust_3cam"])
    for cond in ab.CONDITIONS:  # ablation all_off == baseline numbers
        b = next(r for r in base.run(None) if r["condition"] == cond)
        assert table[(cond, "all_off")]["scene_trust"] == b["scene_trust_3cam"]
        assert table[(cond, "all_off")]["camera_health"] == b["camera_health"]


def test_cost_script_runs_and_is_positive():
    rows = monitor_cost.measure(runs=5, warmup=1)
    assert len(rows) == 4
    for r in rows:
        assert float(r["median_ms"]) > 0 and float(r["p95_ms"]) > 0
