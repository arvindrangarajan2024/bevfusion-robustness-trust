"""Severity-sweep tool on small synthetic stand-in frames (no dataset). Output paths are redirected to tmp."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import monitor_real_severity as sv  # noqa: E402


@pytest.fixture(scope="module")
def swept(tmp_path_factory, img=None):
    d = tmp_path_factory.mktemp("frames")
    rng = np.random.default_rng(0)
    h, w = 450, 800
    yy, xx = np.mgrid[0:h, 0:w]
    base = (xx / w * 120 + 60 + (((yy // 25) + (xx // 25)) % 2) * 60).astype(np.float32)
    rows = []
    for i in range(2):
        g = np.clip(np.roll(base, i * 9, axis=1) + rng.normal(0, 5, (h, w)), 0, 255).astype(np.uint8)
        cv2.imwrite(str(d / f"f{i}.png"), np.stack([g] * 3, -1))
        rows.append(dict(filename=f"f{i}.png", scene="s", condition="day", sample_token=f"t{i}"))
    with open(d / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    res, n = sv.sweep(d)
    return res, n


def test_sweep_shape(swept):
    res, n = swept
    assert n == 2
    assert len(res) == 2 * (1 + len(sv.CORRS) * len(sv.SEVS))  # fixes off/on x (clean + corruptions x severities)


def test_tables_have_every_cell_and_valid_percentages(swept):
    flag_rows, rule_rows = sv.tables(*swept)
    assert len(flag_rows) == 2 * 2 * len(sv.CORRS) * len(sv.SEVS)
    assert len(rule_rows) == len(sv.RULES) * len(sv.CORRS) * len(sv.SEVS)
    assert all(0 <= float(r["pct_flagged"]) <= 100 and 0 <= float(r["clean_pct_flagged"]) <= 100 for r in flag_rows)
    assert all(0 <= float(r["hit_pct"]) <= 100 and 0 <= float(r["clean_trip_pct"]) <= 100 for r in rule_rows)


def test_clean_synthetic_frames_do_not_trip_and_blur_does(swept):
    flag_rows, _ = sv.tables(*swept)
    clean = {(r["level"], r["fixes"]): float(r["clean_pct_flagged"]) for r in flag_rows}
    assert all(v == 0.0 for v in clean.values())
    blur5 = next(r for r in flag_rows if (r["level"], r["fixes"], r["corruption"], r["severity"]) == ("scene", "off", "blur", 5))
    assert float(blur5["pct_flagged"]) == 100.0


def test_writers_and_plot_use_redirected_paths(swept, tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "TABLES", tmp_path)
    monkeypatch.setattr(sv, "FIG", tmp_path / "fig.png")
    flag_rows, rule_rows = sv.tables(*swept)
    sv.write_csv(tmp_path / "a.csv", flag_rows)
    sv.write_md(flag_rows, rule_rows, 2)
    sv.plot(flag_rows, 2)
    assert (tmp_path / "a.csv").stat().st_size > 0 and (tmp_path / "monitor_real_severity.md").exists()
    assert (tmp_path / "fig.png").stat().st_size > 1000
