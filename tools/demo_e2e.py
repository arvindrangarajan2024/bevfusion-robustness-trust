"""End-to-end check of the live demo, no camera needed.

  python tools/demo_e2e.py [--frames data/frames] [--no-real] [--no-window]

Runs scenarios/demo_full.json headless (virtual clock, exact frame counts) on
  (a) two moving synthetic street scenes, and
  (b) real nuScenes-mini CAM_FRONT frames in data/frames, if present (two panels at different positions in the folder),
logs every frame, compares what the slides claim with what happened, and writes
  results/tables/demo_selftest.csv, docs/demo_selftest_report.md,
  results/figures/demo/*.png (synthetic overlay screenshots) and results/figures/demo/demo_rehearsal.mp4.
Real-frame screenshots go to results/figures/demo/real_local/ (gitignored: nuScenes images are not committed).

Nothing here changes a threshold. A claim that disagrees with the data is reported with its real numbers.
"""
import argparse
import csv
import statistics
import sys
import tempfile
from collections import Counter, OrderedDict
from datetime import date
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_demo as ld  # noqa: E402

ROOT = ld.ROOT
SCENARIO = ROOT / "scenarios" / "demo_full.json"
FIG = ROOT / "results" / "figures" / "demo"
SHOTS = [("clean", "01_clean"), ("dark5", "02_dark_sev5"), ("blur5", "03_blur_sev5"),
         ("fog4_off", "04_fog_sev4_fixes_off"), ("fog4_on", "05_fog_sev4_fixes_on"),
         ("glare5_off", "06_glare_sev5_fixes_off"), ("drop_cam2_off", "07_dead_camera_cam2"),
         ("cam2_dark5_off", "08_one_camera_dark_fixes_off"), ("cam2_dark5_on", "09_one_camera_dark_fixes_on")]
NO_CORRUPTION = ("clean", "clear1", "clear2", "clear3", "clear4", "end")


def phase_windows(scn: "ld.Scenario") -> dict:
    starts = [(e["t"], e["phase"]) for e in scn.events if e.get("phase")]
    out = {}
    for i, (t0, name) in enumerate(starts):
        out[name] = (t0, starts[i + 1][0] if i + 1 < len(starts) else scn.duration)
    return out


def run_scenario(argv: list, shots_dir: Path | None, shot_prefix: str = "") -> tuple[list, dict]:
    """Run the demo scenario headless with a log; returns (frames, stats). frames[i] is one dict per frame."""
    scn = ld.Scenario.load(str(SCENARIO))
    wins = phase_windows(scn)
    want = {name: stem for name, stem in SHOTS}
    done = set()
    if shots_dir:
        shots_dir.mkdir(parents=True, exist_ok=True)

    def on_frame(n, t, scene, state, canvas, phase):
        if shots_dir and phase in want and phase not in done:
            t0, t1 = wins[phase]
            if t >= t0 + 0.6 * (t1 - t0):
                cv2.imwrite(str(shots_dir / f"{shot_prefix}{want[phase]}.png"), canvas)
                done.add(phase)

    with tempfile.TemporaryDirectory() as td:
        log = str(Path(td) / "log.csv")
        args = ld.parse_args(argv + ["--scenario", str(SCENARIO), "--headless", "--log", log])
        stats: dict = {}
        code = ld.run(args, on_frame=on_frame, stats_out=stats)
        rows = list(csv.DictReader(open(log)))
    stats["exit_code"] = code
    stats["shots"] = sorted(done)
    cams = sorted({r["camera"] for r in rows}, key=lambda c: next(i for i, r in enumerate(rows) if r["camera"] == c))
    frames = OrderedDict()
    for r in rows:
        f = frames.setdefault(int(r["frame"]), dict(phase=r["phase"], trust=float(r["scene_trust"]),
                                                    untrusted=int(r["untrusted"]), fixes=int(r["fixes"]), cams=[]))
        f["cams"].append(dict(label=r["camera"], health=float(r["health"]), flags=[x for x in r["rules_fired"].split("|") if x],
                              corruption=r["corruption"]))
    return list(frames.values()), stats


def by_phase(frames: list) -> dict:
    out = OrderedDict()
    for f in frames:
        out.setdefault(f["phase"], []).append(f)
    return out


def pct_untrusted(fs: list) -> float:
    return 100.0 * sum(f["untrusted"] for f in fs) / len(fs) if fs else float("nan")


def mean_health(fs: list, cam: int) -> float:
    return statistics.fmean(f["cams"][cam]["health"] for f in fs) if fs else float("nan")


def rule_share(fs: list, cam: int, rule: str) -> float:
    return 100.0 * sum(rule in f["cams"][cam]["flags"] for f in fs) / len(fs) if fs else float("nan")


def phase_table(frames: list) -> list:
    rows = []
    for name, fs in by_phase(frames).items():
        rules = Counter(r for f in fs for c in f["cams"] for r in c["flags"])
        rows.append(dict(phase=name, frames=len(fs), fixes="on" if fs[0]["fixes"] else "off",
                         scene_untrusted_pct=f"{pct_untrusted(fs):.0f}", scene_trust_mean=f"{statistics.fmean(f['trust'] for f in fs):.2f}",
                         camera1_health_mean=f"{mean_health(fs, 0):.2f}",
                         camera2_health_mean=f"{mean_health(fs, 1):.2f}" if len(fs[0]["cams"]) > 1 else "",
                         rules_fired=", ".join(f"{r} {100 * k / (len(fs) * len(fs[0]['cams'])):.0f}%"
                                               for r, k in rules.most_common()) or "none"))
    return rows


def checks(src: str, frames: list, stats: dict) -> list:
    """(source, check, claim, expected, observed, status) rows. Status PASS/FAIL, or INFO when only reported."""
    P = by_phase(frames)
    out = []

    def add(check, claim, expected, observed, ok):
        out.append(dict(source=src, check=check, claim=claim, expected=expected, observed=observed,
                        status="INFO" if ok is None else "PASS" if ok else "FAIL"))

    expected_frames = int(round(ld.Scenario.load(str(SCENARIO)).duration * 30))
    add("frame count", "scenario runs for its full duration at 30 fps", f"{expected_frames} frames", f"{len(frames)} frames",
        len(frames) == expected_frames)
    clean = [f for n in NO_CORRUPTION for f in P.get(n, [])]
    add("clean", "clean frames: scene TRUSTED", "0% UNTRUSTED", f"{pct_untrusted(clean):.1f}% UNTRUSTED over {len(clean)} frames",
        pct_untrusted(clean) == 0)
    for ph, name in (("dark5", "dark severity 5"), ("blur5", "blur severity 5")):
        v = pct_untrusted(P[ph])
        add(ph, f"{name}, both cameras corrupted: scene UNTRUSTED", "100% UNTRUSTED",
            f"{v:.0f}% UNTRUSTED, scene trust mean {statistics.fmean(f['trust'] for f in P[ph]):.2f}, "
            f"camera health {mean_health(P[ph], 0):.2f}/{mean_health(P[ph], 1):.2f}", v == 100)
    v = pct_untrusted(P["glare5_off"])
    add("glare5_off", "glare severity 5 (fixes off): never UNTRUSTED", "0% UNTRUSTED",
        f"{v:.0f}% UNTRUSTED, camera health {mean_health(P['glare5_off'], 0):.2f}", v == 0)
    add("glare5_on", "glare severity 5 with fixes on (reported)", "-",
        f"{pct_untrusted(P['glare5_on']):.0f}% UNTRUSTED, camera health {mean_health(P['glare5_on'], 0):.2f}, "
        f"glare rule fired {rule_share(P['glare5_on'], 0, 'glare'):.0f}%", None)
    off = [pct_untrusted(P[f"fog{s}_off"]) for s in (3, 4, 5)]
    on = [pct_untrusted(P[f"fog{s}_on"]) for s in (3, 4, 5)]
    add("fog_trend", "fog: UNTRUSTED more often at higher severity (fixes off)", "% rises from severity 3 to 5",
        "UNTRUSTED % at sev 3/4/5 = " + "/".join(f"{x:.0f}" for x in off), off[0] <= off[1] <= off[2] and off[2] > off[0])
    add("fog_trend_on", "fog: same trend with fixes on (reported)", "-",
        "UNTRUSTED % at sev 3/4/5 = " + "/".join(f"{x:.0f}" for x in on), None)
    add("fog_fixes", "fog: fixes on UNTRUSTED at least as often as off", "on >= off at each severity",
        f"off {'/'.join(f'{x:.0f}' for x in off)} vs on {'/'.join(f'{x:.0f}' for x in on)}",
        all(b >= a for a, b in zip(off, on)))
    for ph in ("drop_cam2_off", "drop_cam2_on"):
        fs = P[ph]
        dead2, dead1 = rule_share(fs, 1, "dead_camera"), rule_share(fs, 0, "dead_camera")
        add(ph, f"drop camera 2 ({ph[-3:].strip('_')}): dead_camera fires on camera 2 only", "camera 2 100%, camera 1 0%",
            f"camera 2 {dead2:.0f}%, camera 1 {dead1:.0f}%; scene {pct_untrusted(fs):.0f}% UNTRUSTED, "
            f"trust mean {statistics.fmean(f['trust'] for f in fs):.2f}", dead2 == 100 and dead1 == 0)
    base1 = mean_health(clean, 0)
    for ph in ("cam2_dark5_off", "cam2_dark5_on"):
        fs = P[ph]
        h1, h2 = mean_health(fs, 0), mean_health(fs, 1)
        add(ph + "_cameras", f"corrupt only camera 2 ({ph[-3:].strip('_')}): camera 1 stays healthy, camera 2 drops",
            f"camera 1 within 0.10 of its clean mean ({base1:.2f}); camera 2 at least 0.30 below camera 1",
            f"camera 1 {h1:.2f}, camera 2 {h2:.2f}", h1 >= base1 - 0.10 and h2 <= h1 - 0.30)
        add(ph + "_scene", f"corrupt only camera 2: what the scene does (fixes {ph[-3:].strip('_')}, reported)", "-",
            f"{pct_untrusted(fs):.0f}% UNTRUSTED, scene trust mean {statistics.fmean(f['trust'] for f in fs):.2f}", None)
    ms = stats["monitor_ms"]
    med, p95 = statistics.median(ms), sorted(ms)[int(0.95 * (len(ms) - 1))]
    add("monitor_time", "monitor fits the 30 fps frame budget (2 cameras, CPU)", "median < 33 ms",
        f"median {med:.1f} ms, p95 {p95:.1f} ms per frame (both cameras + scene trust)", med < 33)
    add("loop_fps", "headless loop rate (process + render + record, no window, no pacing)", ">= 25 FPS",
        f"{stats['loop_fps']:.0f} FPS", stats["loop_fps"] >= 25)
    return out


def window_fps(seconds_frames: int = 240) -> dict:
    """Display FPS with a real window: pacing off (--fps 120), so this is the most the loop can do."""
    stats: dict = {}
    args = ld.parse_args(["--synthetic", "2", "--fps", "120", "--max-frames", str(seconds_frames), "--screen", "1920x1080"])
    try:
        code = ld.run(args, stats_out=stats)
    except Exception as e:                                    # no desktop session, no GUI build, ...
        return dict(ok=False, note=f"{type(e).__name__}: {e}")
    if code != 0 or stats.get("frames", 0) < seconds_frames:
        return dict(ok=False, note=f"window run did not complete (exit {code}, {stats.get('frames', 0)} frames)")
    return dict(ok=True, fps=stats["loop_fps"], frames=stats["frames"])


def write_outputs(results: dict, window: dict, table_path: Path, report_path: Path):
    allrows = [r for src in results.values() for r in src["checks"]]
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "check", "claim", "expected", "observed", "status"])
        w.writeheader()
        w.writerows(allrows)
    md = [f"# Live demo end-to-end report ({date.today().isoformat()})\n",
          "Generated by `python tools/demo_e2e.py`. Thresholds are the uncalibrated defaults in `configs/monitor.yaml`; the "
          "three fixes are on only in the phases marked `on`. Scenario: `scenarios/demo_full.json` (90 s, 2 cameras, "
          "30 fps, virtual clock so the frame counts are exact). Scene trust = 0.6 x mean camera health + 0.4 x detection "
          "consistency, with consistency fixed at 1.0 (no detector), so the scene banner is UNTRUSTED only if mean camera "
          "health is below about 0.17. In the dark, blur, fog and glare phases the corruption is applied to **both** "
          "cameras; in the `drop_cam2_*` and `cam2_*` phases only camera 2 is corrupted.\n",
          "`PASS`/`FAIL` compare an expectation taken from the slides with what the log shows; `INFO` rows are reported "
          "without an expectation. A `FAIL` means the slide claim disagrees with the data, it is not hidden or tuned away.\n"]
    for src, res in results.items():
        md.append(f"## {src}\n")
        md.append(f"{len(res['frames'])} frames, exit code {res['stats']['exit_code']}.\n")
        md.append("| check | claim | expected | observed | status |\n|---|---|---|---|---|")
        for r in res["checks"]:
            md.append(f"| {r['check']} | {r['claim']} | {r['expected']} | {r['observed']} | **{r['status']}** |")
        md.append("\n### Per-phase numbers\n")
        cols = list(res["phases"][0])
        md.append("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in res["phases"]]
        md.append("")
    md.append("## Display FPS with a window\n")
    md.append(f"{window['fps']:.0f} FPS over {window['frames']} frames (two synthetic panels, pacing off, so the most the loop can do)\n"
              if window.get("ok") else f"Not measured here: {window.get('note', 'skipped')}. Needs a desktop check.\n")
    fails = [r for r in allrows if r["status"] == "FAIL"]
    md.append("## Disagreements with the slides\n")
    md += [f"- **{r['source']} / {r['check']}**: {r['claim']}. Expected {r['expected']}; observed {r['observed']}." for r in fails] \
        or ["None."]
    md.append("")
    report_path.write_text("\n".join(md), encoding="utf8")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--frames", default=str(ROOT / "data" / "frames"))
    p.add_argument("--no-real", action="store_true", help="skip the nuScenes frames run")
    p.add_argument("--no-window", action="store_true", help="skip the windowed FPS measurement")
    p.add_argument("--no-video", action="store_true", help="do not write the rehearsal mp4")
    a = p.parse_args(argv)

    results = OrderedDict()
    FIG.mkdir(parents=True, exist_ok=True)
    rec = [] if a.no_video else ["--record", str(FIG / "demo_rehearsal.mp4")]
    print("synthetic scenes: running the 90 s scenario ...", flush=True)
    frames, stats = run_scenario(["--synthetic", "2"] + rec, FIG)
    results["synthetic scenes (2 moving street scenes)"] = dict(frames=frames, stats=stats, checks=checks(
        "synthetic", frames, stats), phases=phase_table(frames))
    fp = Path(a.frames)
    if not a.no_real and (fp / "manifest.csv").exists():
        print("real nuScenes frames: running the 90 s scenario ...", flush=True)
        frames, stats = run_scenario(["--images", str(fp), "--images", str(fp), "--image-hold", "3"],
                                     FIG / "real_local", "real_")
        results[f"nuScenes-mini CAM_FRONT frames ({len(list(fp.glob('*.jpg')))} images)"] = dict(
            frames=frames, stats=stats, checks=checks("nuscenes", frames, stats), phases=phase_table(frames))
    elif not a.no_real:
        print(f"no frames in {fp}: skipping the real-frame run", flush=True)
    window = dict(ok=False, note="skipped") if a.no_window else window_fps()
    fails = write_outputs(results, window, ROOT / "results" / "tables" / "demo_selftest.csv",
                          ROOT / "docs" / "demo_selftest_report.md")
    n = sum(len(r["checks"]) for r in results.values())
    print(f"wrote results/tables/demo_selftest.csv and docs/demo_selftest_report.md: {n} rows, {len(fails)} disagree")
    for r in fails:
        print(f"  DISAGREES [{r['source']}] {r['check']}: expected {r['expected']}; observed {r['observed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
