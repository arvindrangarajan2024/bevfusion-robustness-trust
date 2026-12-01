"""Real-camera checks for the live demo. Snapshots and logs go to data/camera_tests/ (gitignored, never committed).

  python tools/camera_probe.py discover                       # indices 0-5 with DSHOW and MSMF, snapshot of each
  python tools/camera_probe.py negotiate --cam 0              # 1280x720 / 640x480 / 1920x1080, real FPS over 10 s
  python tools/camera_probe.py negotiate --cam 0 --both 1     # both cameras at once
  python tools/camera_probe.py watch --cam 0 --seconds 5 --label baseline    # brightness / health over time
  python tools/camera_probe.py sweep --cams 0 1               # exposure dark/bright stand-in, then restores auto
  python tools/camera_probe.py unplug --cams 0 1 --seconds 40 # beeps: unplug at 12 s, replug at 22 s

Uses the demo's own health monitor (shared core) on frames resized to 256x704. No threshold is changed.
"""
import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_demo as ld  # noqa: E402

SNAP = ld.ROOT / "data" / "camera_tests"
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}


def fourcc_str(v) -> str:
    v = int(v)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else f"0x{v:08x}"


def cam_props(cap) -> dict:
    g = cap.get
    return dict(width=int(g(cv2.CAP_PROP_FRAME_WIDTH)), height=int(g(cv2.CAP_PROP_FRAME_HEIGHT)), fps=g(cv2.CAP_PROP_FPS),
                fourcc=fourcc_str(g(cv2.CAP_PROP_FOURCC)), auto_exposure=g(cv2.CAP_PROP_AUTO_EXPOSURE),
                exposure=g(cv2.CAP_PROP_EXPOSURE), autofocus=g(cv2.CAP_PROP_AUTOFOCUS), focus=g(cv2.CAP_PROP_FOCUS),
                brightness=g(cv2.CAP_PROP_BRIGHTNESS), gain=g(cv2.CAP_PROP_GAIN), gamma=g(cv2.CAP_PROP_GAMMA), contrast=g(cv2.CAP_PROP_CONTRAST), backend=cap.getBackendName())


def stats(img) -> dict:
    b, sharp, contrast = ld.health.image_stats(img)
    return dict(mean=round(float(b), 1), sharpness=round(float(sharp), 1), contrast=round(float(contrast), 1),
                saturated_pct=round(100 * float(ld.health.saturated_fraction(img)), 2))


def open_cap(idx, bname, w=1280, h=720, fourcc="MJPG"):
    cap = cv2.VideoCapture(idx, BACKENDS[bname])
    if not cap.isOpened():
        cap.release()
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def grab(cap, tries=40):
    """Read until a usable frame arrives (cameras need a moment); returns the last good one."""
    last = None
    for _ in range(tries):
        ok, fr = cap.read()
        if ok and fr is not None and fr.size:
            last = fr
    return last


def discover(a):
    SNAP.mkdir(parents=True, exist_ok=True)
    for bname in BACKENDS:
        for i in range(6):
            t0 = time.time()
            cap = open_cap(i, bname)
            if cap is None:
                print(f"{bname} index {i}: not available ({time.time() - t0:.1f}s)", flush=True)
                continue
            fr = grab(cap)
            props = cam_props(cap)
            cap.release()
            if fr is None:
                print(f"{bname} index {i}: opened but no frames; {props}", flush=True)
                continue
            path = SNAP / f"discover_{bname}_idx{i}.jpg"
            cv2.imwrite(str(path), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"{bname} index {i}: OPEN {fr.shape[1]}x{fr.shape[0]}  {stats(fr)}  props={props}  snapshot={path}", flush=True)


def measure(cap, seconds, label=""):
    """Read as fast as the camera delivers; returns frames, failed reads, fps and the largest gap between frames."""
    n = fail = 0
    gaps, last = [], None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, fr = cap.read()
        now = time.perf_counter()
        if ok and fr is not None and fr.size:
            n += 1
            if last is not None:
                gaps.append(now - last)
            last = now
        else:
            fail += 1
            time.sleep(0.005)
    el = time.perf_counter() - t0
    return dict(label=label, frames=n, failed_reads=fail, fps=round(n / el, 2), max_gap_ms=round(1000 * max(gaps), 1) if gaps else None,
                p95_gap_ms=round(1000 * float(np.percentile(gaps, 95)), 1) if gaps else None)


def negotiate(a):
    SNAP.mkdir(parents=True, exist_ok=True)
    reqs = [(1280, 720, "MJPG", 10.0), (640, 480, "MJPG", 3.0), (1920, 1080, "MJPG", 3.0), (1280, 720, None, 3.0),
            (640, 480, "YUY2", 3.0)]
    cams = [a.cam] + ([a.both] if a.both is not None else [])
    if a.both is None:
        for w, h, fc, secs in reqs:
            cap = open_cap(a.cam, a.backend, w, h, fc)
            if cap is None:
                print(f"cam {a.cam} request {w}x{h} {fc}: cannot open", flush=True)
                continue
            fr = grab(cap, 10)
            props = cam_props(cap)
            m = measure(cap, secs)
            cap.release()
            print(f"cam {a.cam} request {w}x{h} {fc or 'default'}: delivered {props['width']}x{props['height']} "
                  f"{props['fourcc']} (prop fps {props['fps']:.1f}); measured {m}", flush=True)
        return
    caps = [open_cap(c, a.backend, 1280, 720, "MJPG") for c in cams]
    if any(c is None for c in caps):
        print("could not open both cameras:", [c is not None for c in caps])
        return
    for c in caps:
        grab(c, 10)
    results = [None, None]

    def work(i):
        results[i] = measure(caps[i], 10.0, f"cam {cams[i]}")
    th = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    for c, r in zip(caps, results):
        print(f"both at once, {r['label']}: {cam_props(c)['width']}x{cam_props(c)['height']} {cam_props(c)['fourcc']}  {r}", flush=True)
        c.release()


def watch(a):
    """Sample brightness and the monitor's verdict every 0.25 s for `seconds`."""
    SNAP.mkdir(parents=True, exist_ok=True)
    cfg_off, cfg_on = ld.load_cfgs()
    cfg = cfg_on if a.fixes else cfg_off
    cap = open_cap(a.cam, a.backend)
    if cap is None:
        print("cannot open camera", a.cam)
        return 1
    grab(cap, 10)
    if a.cues:
        import winsound

        def cue():                                     # 1 long beep = start (cover / aim), 2 short = stop
            t_cue = time.perf_counter()
            for k, tc in enumerate(a.cues):
                time.sleep(max(0.0, tc - (time.perf_counter() - t_cue)))
                if k % 2 == 0:
                    winsound.Beep(1500, 700)
                else:
                    winsound.Beep(900, 250)
                    winsound.Beep(900, 250)
        threading.Thread(target=cue, daemon=True).start()
    rows, t0, nxt, best = [], time.perf_counter(), 0.0, None
    while time.perf_counter() - t0 < a.seconds:
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        t = time.perf_counter() - t0
        if t >= nxt:
            nxt += 0.25
            proc = ld.to_model_input(fr)
            h = ld.health.camera_health(proc, cfg)
            trust, untrusted = ld.health.scene_trust([h.score], 1.0, cfg)
            st = stats(proc)
            rows.append(dict(t=round(t, 2), health=round(h.score, 3), flags="|".join(h.flags), scene_trust_1cam=round(trust, 3),
                             untrusted=int(untrusted), **st))
            best = fr
    cap.release()
    if best is not None:
        cv2.imwrite(str(SNAP / f"watch_{a.label}_cam{a.cam}.jpg"), best, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(SNAP / f"watch_{a.label}_cam{a.cam}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows[::2]:
        print(r, flush=True)
    if a.cues:
        print("cue times (s):", a.cues, flush=True)
    means = [r["mean"] for r in rows]
    print(f"SUMMARY {a.label} cam {a.cam}: brightness mean {min(means)}..{max(means)}, health {min(r['health'] for r in rows)}.."
          f"{max(r['health'] for r in rows)}, flags seen: {sorted({f for r in rows for f in r['flags'].split('|') if f})}, "
          f"UNTRUSTED samples {sum(r['untrusted'] for r in rows)}/{len(rows)}", flush=True)
    return 0


PROPS = {"exposure": cv2.CAP_PROP_EXPOSURE, "brightness": cv2.CAP_PROP_BRIGHTNESS, "gamma": cv2.CAP_PROP_GAMMA}


def settle_read(cap, secs=1.5):
    """Let auto-exposure / the driver settle, then return the newest frame."""
    t0, fr = time.perf_counter(), None
    while time.perf_counter() - t0 < secs:
        ok, f = cap.read()
        if ok and f is not None and f.size:
            fr = f
    return fr


def sweep(a):
    """Software stand-in for the physical tests: drive each camera's real exposure property dark and bright, report the
    monitor's verdict at each step, then restore auto-exposure and the recorded original values."""
    SNAP.mkdir(parents=True, exist_ok=True)
    cfg_off, cfg_on = ld.load_cfgs()
    caps = {i: open_cap(i, a.backend) for i in a.cams}
    if any(c is None for c in caps.values()):
        print("cannot open", [i for i, c in caps.items() if c is None])
        return 1
    for c in caps.values():
        settle_read(c, 1.0)
    orig = {i: cam_props(c) for i, c in caps.items()}
    for i, o in orig.items():
        print(f"ORIGINAL cam {i}: " + ", ".join(f"{k}={o[k]}" for k in ("auto_exposure", "exposure", "brightness", "gain", "gamma", "contrast", "autofocus", "focus")), flush=True)
    rows = []

    def step(label, exp):
        res = {}
        for i, c in caps.items():
            if a.prop == "exposure":
                c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)        # manual exposure
            c.set(PROPS[a.prop], exp)
        for i, c in caps.items():
            fr = settle_read(c, a.settle)
            proc = ld.to_model_input(fr)
            hs = {"off": ld.health.camera_health(proc, cfg_off), "on": ld.health.camera_health(proc, cfg_on)}
            res[i] = (fr, proc, hs, stats(proc))
        for mode, cfg in (("off", cfg_off), ("on", cfg_on)):
            scores = [res[i][2][mode].score for i in a.cams]
            trust, untr = ld.health.scene_trust(scores, 1.0, cfg)
            for i in a.cams:
                h = res[i][2][mode]
                st = res[i][3]
                rows.append(dict(step=label, prop=a.prop, value=exp, fixes=mode, cam=i, brightness=st["mean"], saturated_pct=st["saturated_pct"],
                                 health=round(h.score, 3), flags="|".join(h.flags), scene_trust=round(trust, 3), untrusted=int(untr)))
                print(f"{label:9s} {a.prop}={exp:6.1f} fixes {mode:3s} cam {i}: brightness {st['mean']:6.1f} sat {st['saturated_pct']:5.2f}% "
                      f"health {h.score:.3f} rules [{','.join(h.flags)}] scene trust {trust:.3f} {'UNTRUSTED' if untr else 'trusted'}", flush=True)
        for i in a.cams:
            cv2.imwrite(str(SNAP / f"sweep_{label}_cam{i}.jpg"), res[i][0], [cv2.IMWRITE_JPEG_QUALITY, 85])

    try:
        for e in a.dark:
            step(f"dark{e:g}", e)
        for e in a.bright:
            step(f"bright{e:g}", e)
    finally:
        for i, c in caps.items():
            c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)            # back to automatic
            if a.prop != "exposure":
                c.set(PROPS[a.prop], orig[i][a.prop])          # brightness / gamma back to the recorded value
        time.sleep(0.5)
        for i, c in caps.items():
            settle_read(c, 3.0)
            print(f"RESTORED cam {i}: " + ", ".join(f"{k}={v}" for k, v in cam_props(c).items() if k in ("auto_exposure", "exposure", "brightness", "gain", "gamma", "contrast")), flush=True)
            c.release()
    with open(SNAP / f"sweep_{a.prop}_{'_'.join(map(str, a.cams))}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


def unplug(a):
    """Run the demo loop headless on real cameras and log signal state; beeps tell you when to unplug / replug."""
    import winsound
    SNAP.mkdir(parents=True, exist_ok=True)
    log = []

    def on_frame(n, t, scene, state, canvas, phase):
        log.append((time.perf_counter(), [c.signal for c in scene.cams], [round(c.score, 2) for c in scene.cams],
                    [",".join(c.flags) for c in scene.cams]))

    def beeps():
        time.sleep(a.unplug_at)
        winsound.Beep(1500, 700)
        print(">>> UNPLUG NOW", flush=True)
        time.sleep(a.replug_at - a.unplug_at)
        winsound.Beep(900, 300)
        winsound.Beep(900, 300)
        print(">>> REPLUG NOW", flush=True)
    threading.Thread(target=beeps, daemon=True).start()
    args = ld.parse_args(["--cams", *map(str, a.cams), "--headless", "--max-frames", str(int(a.seconds * 30))])
    stats_out = {}
    t_start = time.perf_counter()
    ld.run(args, on_frame=on_frame, stats_out=stats_out)
    prev = None
    for ts, sig, sc, fl in log:
        key = tuple(sig)
        if key != prev:
            print(f"t={ts - log[0][0]:5.1f}s signal per camera = {sig}  health = {sc}  rules = {fl}", flush=True)
            prev = key
    print(f"frames {stats_out['frames']}, loop fps {stats_out['loop_fps']:.1f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    n = sub.add_parser("negotiate")
    n.add_argument("--cam", type=int, required=True)
    n.add_argument("--both", type=int, default=None, help="second camera index: run both at once")
    n.add_argument("--backend", default="DSHOW", choices=list(BACKENDS))
    w = sub.add_parser("watch")
    w.add_argument("--cam", type=int, required=True)
    w.add_argument("--seconds", type=float, default=5)
    w.add_argument("--label", default="run")
    w.add_argument("--backend", default="DSHOW", choices=list(BACKENDS))
    w.add_argument("--fixes", action="store_true")
    w.add_argument("--cues", type=float, nargs="*", default=[], help="beep at these seconds (long beep, then 2 short)")
    sw = sub.add_parser("sweep", help="drive exposure dark / bright on real cameras, report verdicts, then restore")
    sw.add_argument("--cams", type=int, nargs="+", required=True)
    sw.add_argument("--backend", default="DSHOW", choices=list(BACKENDS))
    sw.add_argument("--prop", default="exposure", choices=list(PROPS), help="which property to drive")
    sw.add_argument("--dark", type=float, nargs="*", default=[-3, -5, -6, -7, -8, -9, -10, -11])
    sw.add_argument("--bright", type=float, nargs="*", default=[0, -1, -2])
    sw.add_argument("--settle", type=float, default=1.5)
    u = sub.add_parser("unplug")
    u.add_argument("--cams", type=int, nargs="+", required=True)
    u.add_argument("--seconds", type=float, default=40)
    u.add_argument("--unplug-at", type=float, default=12)
    u.add_argument("--replug-at", type=float, default=22)
    a = p.parse_args()
    cv2.setLogLevel(0)
    return {"discover": discover, "negotiate": negotiate, "watch": watch, "sweep": sweep, "unplug": unplug}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
