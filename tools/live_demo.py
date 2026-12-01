"""Live demo: camera(s) -> fault injector -> trust monitor -> overlay + mp4 recorder (plain Python + OpenCV, CPU only).

  python tools/live_demo.py --cams 0 1 --record demo_out.mp4      # laptop webcam + USB camera
  python tools/live_demo.py --video a.mp4 --video b.mp4           # two video panels
  python tools/live_demo.py --images some_dir                     # still images
  python tools/live_demo.py --list-cams                           # probe camera indices 0-5
  python tools/live_demo.py --selftest                            # headless check, no camera or window

The corruption and monitor code is the shared core, not a copy:
  fault_injector.corruptions.apply(img, type, severity)   and   trust_monitor.health.camera_health / scene_trust.
Every frame is resized to the model-input size 256x704 (a plain stretch, not a crop) BEFORE it is corrupted and
scored, so the live numbers use the same code path as the offline tools. The detector is not running, so
detection consistency is fixed at 1.0 (scene trust is then 0.6 * mean camera health + 0.4). Thresholds are the
uncalibrated defaults from configs/monitor.yaml; the three fixes (glare, worst-camera cap, haze) are OFF unless
you press F (or pass --fixes), which loads configs/monitor_fixes.yaml.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import math
import os
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("fault_injector", "trust_monitor"):
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / _pkg))
from fault_injector import corruptions  # noqa: E402
from trust_monitor import health  # noqa: E402

PROC_H, PROC_W = 256, 704          # model-input size used for corruption + monitoring
WINDOW = "trust monitor live demo"
CORR_KEYS = {"d": "dark", "b": "blur", "f": "fog", "g": "glare", "x": "drop", "0": "none"}
CORR_ORDER = ["fog", "dark", "glare", "blur", "drop"]
STALE_S = 1.5                       # no new frame for this long = NO SIGNAL
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, AMBER, RED, ORANGE = (60, 200, 60), (0, 190, 255), (60, 60, 230), (0, 140, 255)


# ----------------------------------------------------------------------------------------- config / state
def load_cfgs() -> tuple[dict, dict]:
    """(fixes off, fixes on). Both come from the repo's config files; no threshold is changed here."""
    off = yaml.safe_load(open(ROOT / "configs" / "monitor.yaml")) or {}
    on = yaml.safe_load(open(ROOT / "configs" / "monitor_fixes.yaml")) or {}
    return off, on


@dataclass
class DemoState:
    n_cams: int
    corruption: str = "none"
    severity: int = 3
    target: int = 0                 # camera index, or n_cams meaning ALL cameras
    fixes: bool = False
    show_help: bool = False

    def target_label(self) -> str:
        return "ALL" if self.target >= self.n_cams else f"cam {self.target}"


def handle_key(state: DemoState, key: int) -> str | None:
    """Update state for one key code. Returns 'quit', 'record', 'screenshot' or None."""
    if key is None or key < 0:
        return None
    k = key & 0xFF
    if k in (27,) or chr(k) in ("q", "Q"):
        return "quit"
    ch = chr(k)
    if ch in ("F", "m", "M"):       # capital F = fixes (lower-case f = fog)
        state.fixes = not state.fixes
    elif ch.lower() in CORR_KEYS:
        state.corruption = CORR_KEYS[ch.lower()]
    elif ch in ("+", "="):
        state.severity = min(5, state.severity + 1)
    elif ch in ("-", "_"):
        state.severity = max(1, state.severity - 1)
    elif k == 9:                    # TAB
        state.target = (state.target + 1) % (state.n_cams + 1) if state.n_cams > 1 else 0
    elif ch in ("h", "H"):
        state.show_help = not state.show_help
    elif ch in ("r", "R"):
        return "record"
    elif ch in ("s", "S"):
        return "screenshot"
    return None


# ----------------------------------------------------------------------------------------- frame sources
class FrameSource:
    """read() returns the latest BGR frame, or None for NO SIGNAL."""
    label = "source"

    def read(self):
        raise NotImplementedError

    def close(self):
        pass


def default_backend() -> int:
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def open_camera(index: int, size=(1280, 720), backends=None):
    """Try the requested size, then 640x480. MJPG is requested first (needed for 720p+ over USB 2).
    Returns (capture, (w, h), backend_name) or None."""
    if backends is None:
        backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)] if sys.platform == "win32" \
            else [("ANY", cv2.CAP_ANY)]
    sizes = [tuple(size)] + ([(640, 480)] if tuple(size) != (640, 480) else [])
    for bname, backend in backends:
        for w, h in sizes:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                break                               # this backend cannot open the index at all
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(15):                     # the first frames are often black or empty
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    return cap, (frame.shape[1], frame.shape[0]), bname
            cap.release()
    return None


class CameraSource(FrameSource):
    """USB / built-in camera read in a background thread so the display never waits on the device.

    If the camera cannot be opened, or stops delivering frames for STALE_S seconds, read() returns None
    (NO SIGNAL) and the thread keeps trying to reopen it every 2 s."""

    def __init__(self, index: int, size=(1280, 720), backends=None, start: bool = True):
        self.index, self.size, self.backends = index, size, backends
        self.label = f"CAM {index}"
        self._frame, self._ts, self._lock = None, 0.0, threading.Lock()
        self._stop = threading.Event()
        self.info = "not opened"
        self._thread = threading.Thread(target=self._run, daemon=True)
        if start:
            self._thread.start()

    def _run(self):
        cap = None
        last_try = 0.0
        while not self._stop.is_set():
            try:
                if cap is None:
                    if time.time() - last_try < 2.0:
                        time.sleep(0.05)
                        continue
                    last_try = time.time()
                    opened = open_camera(self.index, self.size, self.backends)
                    if opened is None:
                        self.info = "cannot open"
                        continue
                    cap, (w, h), bname = opened
                    self.info = f"{w}x{h} {bname}"
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    with self._lock:
                        self._frame, self._ts = frame, time.time()
                else:
                    time.sleep(0.01)
                    if time.time() - self._ts > STALE_S:        # device gone: drop it and re-probe
                        cap.release()
                        cap, self.info = None, "lost"
            except Exception as e:                              # never let the thread die
                self.info = f"error: {e}"
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(0.5)
        if cap is not None:
            cap.release()

    def wait_ready(self, timeout: float = 4.0) -> bool:
        """Block until the first frame arrives (cameras take a second to open) or the timeout passes."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self._frame is not None:
                    return True
            time.sleep(0.05)
        return False

    def read(self):
        with self._lock:
            if self._frame is None or time.time() - self._ts > STALE_S:
                return None
            return self._frame.copy()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class VideoSource(FrameSource):
    """Video file, looped. One frame per read()."""

    def __init__(self, path: str):
        self.path = str(path)
        self.label = f"VIDEO {Path(path).name}"
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            print(f"WARNING: cannot open video {self.path}; this panel will show NO SIGNAL", flush=True)

    def read(self):
        if not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class ImageDirSource(FrameSource):
    """Still images from a folder, cycled (a new image every `hold` reads)."""

    def __init__(self, folder: str, hold: int = 30):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        self.label = f"IMAGES {Path(folder).name}"
        self.hold, self.n, self._cache = hold, 0, {}

    def read(self):
        if not self.files:
            return None
        i = (self.n // self.hold) % len(self.files)
        self.n += 1
        if i not in self._cache:
            self._cache = {i: cv2.imread(str(self.files[i]))}
        return self._cache[i]


class SyntheticSource(FrameSource):
    """Moving synthetic frame (same generator as the unit tests / monitor_baseline). Used by --selftest."""

    def __init__(self, seed: int = 0, h: int = 450, w: int = 800):
        from monitor_baseline import synthetic_frame
        self.label = f"SYNTHETIC {seed}"
        self.base, self.n = synthetic_frame(seed, h, w), 0

    def read(self):
        self.n += 1
        return np.roll(self.base, self.n * 3, axis=1)


# ----------------------------------------------------------------------------------------- processing
def to_model_input(frame: np.ndarray) -> np.ndarray:
    """Plain stretch to 256x704 (the model-input size)."""
    return cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)


@dataclass
class CamResult:
    label: str
    signal: bool
    image: np.ndarray               # what the monitor saw (256x704)
    applied: str | None             # corruption actually applied to this camera, or None
    severity: int
    score: float
    flags: list = field(default_factory=list)


@dataclass
class SceneResult:
    cams: list
    trust: float
    untrusted: bool
    monitor_ms: float


def score_frame(proc: np.ndarray, corruption: str, severity: int, cfg: dict | None):
    """Shared-core call for one camera: corrupt (if asked) then score. Returns (image, CameraHealth)."""
    img = corruptions.apply(proc, corruption, severity) if corruption != "none" else proc
    return img, health.camera_health(img, cfg)


def process(frames: list, labels: list, state: DemoState, cfg_off: dict, cfg_on: dict) -> SceneResult:
    """frames[i] is a BGR frame or None (NO SIGNAL, handled as a dead camera)."""
    cfg = cfg_on if state.fixes else cfg_off
    cams, mon = [], 0.0
    for i, raw in enumerate(frames):
        signal_ok = raw is not None
        proc = to_model_input(raw) if signal_ok else np.zeros((PROC_H, PROC_W, 3), np.uint8)
        hit = signal_ok and state.corruption != "none" and state.target in (i, state.n_cams)
        img = corruptions.apply(proc, state.corruption, state.severity) if hit else proc
        t0 = time.perf_counter()
        h = health.camera_health(img, cfg)
        mon += time.perf_counter() - t0
        cams.append(CamResult(labels[i], signal_ok, img, state.corruption if hit else None, state.severity,
                              h.score, list(h.flags)))
    t0 = time.perf_counter()
    trust, untrusted = health.scene_trust([c.score for c in cams], 1.0, cfg)
    mon += time.perf_counter() - t0
    return SceneResult(cams, trust, untrusted, mon * 1000.0)


# ----------------------------------------------------------------------------------------- overlay
def put_text(img, text, org, scale=0.7, color=WHITE, thick=2):
    """Text with a dark outline so it stays readable over any frame."""
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, text, org, font, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def health_color(score: float):
    return GREEN if score >= 0.7 else AMBER if score >= 0.4 else RED


HELP_LINES = [
    "KEYS", "f fog   d dark   g glare   b blur   x drop (dead camera)   0 clear",
    "+ / -   severity 1-5", "TAB   which camera gets the corruption (cam 0, cam 1, ..., ALL)",
    "F (or m)   monitor fixes on/off   (capital F; lower-case f is fog)",
    "r record start/stop   s screenshot   h this help   q or ESC quit",
]


def render(scene: SceneResult, state: DemoState, stats: dict, scale: float = 1.25) -> np.ndarray:
    """Compose the demo window as one BGR array (also what gets recorded)."""
    pw, ph = int(PROC_W * scale), int(PROC_H * scale)
    banner_h, foot_h = int(70 * scale / 1.25), int(60 * scale / 1.25)
    f = 0.8 * scale / 1.25
    canvas = np.full((banner_h + ph * len(scene.cams) + foot_h, pw, 3), 24, np.uint8)

    # scene banner
    bg = (0, 110, 0) if not scene.untrusted else (0, 0, 170)
    canvas[:banner_h] = bg
    verdict = "UNTRUSTED" if scene.untrusted else "TRUSTED"
    put_text(canvas, f"SCENE TRUST {scene.trust:.2f}  {verdict}", (12, int(banner_h * 0.52)), 1.25 * f)
    put_text(canvas, "trust = 0.6 x mean(camera health) + 0.4 x consistency (fixed 1.0, no detector). UNTRUSTED < 0.5",
             (12, int(banner_h * 0.88)), 0.5 * f, (230, 230, 230), 1)

    # camera panels
    for i, c in enumerate(scene.cams):
        y0 = banner_h + i * ph
        panel = cv2.resize(c.image, (pw, ph), interpolation=cv2.INTER_LINEAR) if c.signal \
            else np.full((ph, pw, 3), 40, np.uint8)
        cv2.rectangle(panel, (0, 0), (pw - 1, ph - 1), health_color(c.score), 6)
        put_text(panel, f"{c.label}", (14, int(30 * f / 0.8)), 0.8 * f)
        put_text(panel, f"CAMERA HEALTH {c.score:.2f}", (14, int(72 * f / 0.8)), 1.0 * f, health_color(c.score), 2)
        fired = ", ".join(c.flags) if c.flags else "none"
        put_text(panel, f"rules fired: {fired}", (14, int(108 * f / 0.8)), 0.75 * f, WHITE, 2)
        if not c.signal:
            put_text(panel, "NO SIGNAL", (pw // 2 - int(150 * f / 0.8), ph // 2 + 10), 1.8 * f, RED, 3)
            put_text(panel, "(handled as a dead camera)", (pw // 2 - int(150 * f / 0.8), ph // 2 + int(50 * f / 0.8)),
                     0.7 * f)
            tag, tcol = "NO SIGNAL", RED
        elif c.applied:
            tag = f"INJECTED: {c.applied}" + ("" if c.applied == "drop" else f" severity {c.severity}")
            tcol = ORANGE
        else:
            tag, tcol = "REAL CAMERA", GREEN
        put_text(panel, tag, (14, ph - 16), 0.9 * f, tcol, 2)
        canvas[y0:y0 + ph] = panel

    # footer
    y = banner_h + ph * len(scene.cams)
    canvas[y:] = (16, 16, 16)
    rec = f"   REC {stats.get('rec_s', 0):.0f}s" if stats.get("recording") else ""
    put_text(canvas, f"FPS {stats.get('fps', 0):.0f} | monitor {scene.monitor_ms:.1f} ms | "
                     f"fixes {'ON' if state.fixes else 'OFF'} | processed at {PROC_H}x{PROC_W}",
             (10, y + int(24 * f / 0.8)), 0.55 * f, WHITE, 1)
    put_text(canvas, f"{rec}" if rec else "", (pw - int(170 * f / 0.8), y + int(24 * f / 0.8)), 0.6 * f, RED, 2)
    put_text(canvas, f"corruption: {state.corruption} sev {state.severity} -> {state.target_label()} | "
                     "UNCALIBRATED THRESHOLDS | h = keys",
             (10, y + int(50 * f / 0.8)), 0.55 * f, ORANGE, 1)

    if state.show_help:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (20, banner_h + 10), (pw - 20, banner_h + 20 + 38 * len(HELP_LINES)), BLACK, -1)
        canvas = cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0)
        for j, line in enumerate(HELP_LINES):
            put_text(canvas, line, (34, banner_h + 44 + 38 * j), 0.62 * f, WHITE if j else AMBER, 1 if j else 2)
    return canvas


# ----------------------------------------------------------------------------------------- recording
def verify_video(path: str) -> tuple[bool, int, tuple[int, int]]:
    """Reopen the file and count the frames that actually decode."""
    cap = cv2.VideoCapture(str(path))
    n, size = 0, (0, 0)
    while cap.isOpened() and n < 200000:
        ok, fr = cap.read()
        if not ok:
            break
        size = (fr.shape[1], fr.shape[0])
        n += 1
    cap.release()
    return n > 0, n, size


class Recorder:
    """Real-time mp4 recorder. mp4v first, MJPG .avi if mp4v cannot be opened.

    Frames are time-stamped: if the loop runs slower than `fps`, the last frame is repeated so the video plays
    back at real speed. OpenCV has no flush call: an mp4 only becomes playable when close() writes its index,
    which happens on q, window close, Ctrl+C, SIGTERM and normal exit. If the process is killed hard the mp4 is
    lost; --codec mjpg (.avi) is the crash-tolerant choice."""

    def __init__(self, path: str, size: tuple[int, int], fps: float = 30.0, codec: str = "mp4v"):
        self.size, self.fps = size, fps
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.writer, self.codec = None, None
        attempts = [("mp4v", self.path)] if codec == "mp4v" else []
        attempts.append(("MJPG", str(Path(self.path).with_suffix(".avi"))))
        for cc, p in attempts:
            w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*cc), fps, size)
            if w.isOpened():
                self.writer, self.codec, self.path = w, cc, p
                break
            w.release()
        if self.writer is None:
            raise RuntimeError(f"could not open a video writer for {path}")
        self.t0, self.written = None, 0

    def write(self, frame: np.ndarray, now: float | None = None):
        now = time.perf_counter() if now is None else now
        if self.t0 is None:
            self.t0 = now
        due = int((now - self.t0) * self.fps) + 1
        for _ in range(max(1, min(due - self.written, 5))):
            self.writer.write(frame)
            self.written += 1

    def elapsed(self, now: float | None = None) -> float:
        return 0.0 if self.t0 is None else (time.perf_counter() if now is None else now) - self.t0

    def close(self) -> str:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.path


class RecordingManager:
    """Owns the current Recorder; start/stop from the r key, --record, or exit."""

    def __init__(self, base: str | None, size, fps: float, codec: str):
        self.base, self.size, self.fps, self.codec = base, size, fps, codec
        self.rec, self.count, self.saved = None, 0, []

    def start(self):
        if self.rec is not None:
            return
        if self.base and self.count == 0:
            path = self.base
        elif self.base:
            p = Path(self.base)
            path = str(p.with_name(f"{p.stem}_{self.count + 1}{p.suffix}"))
        else:
            path = f"demo_out_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.count += 1
        self.rec = Recorder(path, self.size, self.fps, self.codec)
        print(f"recording -> {self.rec.path} ({self.rec.codec})", flush=True)

    def stop(self):
        if self.rec is None:
            return
        path = self.rec.close()
        self.rec = None
        ok, n, size = verify_video(path)
        self.saved.append(path)
        print(f"saved {path}: {'OK' if ok else 'PROBLEM - no frames decoded'}, {n} frames, {size[0]}x{size[1]}",
              flush=True)

    @property
    def recording(self) -> bool:
        return self.rec is not None


class DemoLog:
    FIELDS = ["timestamp", "frame", "camera", "corruption", "severity", "health", "rules_fired", "scene_trust",
              "untrusted", "fixes"]

    def __init__(self, path: str):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.FIELDS)
        self.last = time.time()

    def write(self, frame_no: int, scene: SceneResult, state: DemoState):
        ts = datetime.now().isoformat(timespec="milliseconds")
        for c in scene.cams:
            corr = c.applied or ("no_signal" if not c.signal else "real")
            self.w.writerow([ts, frame_no, c.label, corr, c.severity if c.applied else "", f"{c.score:.4f}",
                             "|".join(c.flags), f"{scene.trust:.4f}", int(scene.untrusted), int(state.fixes)])
        if time.time() - self.last > 2.0:
            self.f.flush()
            self.last = time.time()

    def close(self):
        self.f.close()


# ----------------------------------------------------------------------------------------- CLI helpers
def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def list_cams(size=(1280, 720)) -> list[tuple[int, str]]:
    """Probe indices 0-5. OpenCV cannot give camera names, only indices and resolutions."""
    out = []
    for i in range(6):
        r = open_camera(i, size)
        if r is None:
            line = f"index {i}: not available"
        else:
            cap, (w, h), bname = r
            cap.release()
            line = f"index {i}: OPEN {w}x{h} ({bname})"
        print(line, flush=True)
        out.append((i, line))
    return out


def build_sources(args) -> list[FrameSource]:
    srcs: list[FrameSource] = [CameraSource(i, args.size) for i in (args.cams or [])]
    srcs += [VideoSource(p) for p in (args.video or [])]
    srcs += [ImageDirSource(d) for d in (args.images or [])]
    return srcs or [CameraSource(0, args.size)]


# ----------------------------------------------------------------------------------------- main loop
def run(args, sources: list[FrameSource] | None = None) -> int:
    cfg_off, cfg_on = load_cfgs()
    sources = sources or build_sources(args)
    for s in sources:
        if isinstance(s, CameraSource) and not s.wait_ready():
            print(f"{s.label}: no frames after 4 s ({s.info}); it will show NO SIGNAL until it appears", flush=True)
    labels = [s.label for s in sources]
    state = DemoState(n_cams=len(sources), fixes=args.fixes)
    scale = args.scale
    canvas0 = render(process([None] * len(sources), labels, state, cfg_off, cfg_on), state, {}, scale)
    size = (canvas0.shape[1], canvas0.shape[0])
    rec = RecordingManager(args.record, size, args.fps, args.codec)
    log = DemoLog(args.log) if args.log else None
    if args.record:
        rec.start()
    atexit.register(rec.stop)
    def _raise_interrupt(*_):
        raise KeyboardInterrupt()

    for sig in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            try:
                signal.signal(getattr(signal, sig), _raise_interrupt)
            except Exception:
                pass

    shown, n, fps, t_prev, status = False, 0, 0.0, time.perf_counter(), 0
    try:
        while True:
            t0 = time.perf_counter()
            scene = process([s.read() for s in sources], labels, state, cfg_off, cfg_on)
            stats = {"fps": fps, "recording": rec.recording, "rec_s": rec.rec.elapsed() if rec.rec else 0.0}
            canvas = render(scene, state, stats, scale)
            if rec.rec:
                rec.rec.write(canvas)
            if log:
                log.write(n, scene, state)
            n += 1
            action = None
            if not args.headless:
                try:
                    cv2.imshow(WINDOW, canvas)
                except cv2.error as e:
                    print("cannot open a window: this OpenCV build has no GUI (opencv-python-headless wins over "
                          "opencv-python). Fix: pip uninstall -y opencv-python-headless opencv-python && "
                          "pip install opencv-python==4.11.0.86", e, flush=True)
                    return 1
                shown = True
                action = handle_key(state, cv2.waitKey(1))
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    action = "quit"
            if action == "quit" or (args.max_frames and n >= args.max_frames):
                break
            if action == "record":
                rec.stop() if rec.recording else rec.start()
            elif action == "screenshot":
                Path("demo_shots").mkdir(exist_ok=True)
                p = f"demo_shots/shot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(p, canvas)
                print("screenshot", p, flush=True)
            wait = 1.0 / args.fps - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
    except KeyboardInterrupt:
        print("interrupted, finalizing", flush=True)
    finally:
        rec.stop()
        for s in sources:
            s.close()
        if log:
            log.close()
        if shown:
            cv2.destroyAllWindows()
    ok = all(verify_video(p)[0] for p in rec.saved)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------- selftest
def selftest() -> int:
    """100 synthetic frames through every corruption x severity, fixes off and on, with a NO SIGNAL stretch,
    overlay rendering and a short record/readback. Headless, no camera."""
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    cfg_off, cfg_on = load_cfgs()
    srcs = [SyntheticSource(0), SyntheticSource(1)]
    labels = [s.label for s in srcs]
    state = DemoState(n_cams=2)
    seen = set()
    shapes = set()
    frames_out = []
    for i in range(100):
        state.severity = i % 5 + 1
        state.corruption = (["none"] + CORR_ORDER)[(i // 5) % 6]
        state.target = (i // 30) % 3
        state.fixes = (i // 30) % 2 == 1
        raw = [s.read() for s in srcs]
        if 40 <= i < 46:
            raw[1] = None                                   # NO SIGNAL stretch on camera 1
        scene = process(raw, labels, state, cfg_off, cfg_on)
        seen.add((state.corruption, state.severity, state.fixes))
        check(math.isfinite(scene.trust) and 0.0 <= scene.trust <= 1.0, f"frame {i}: scene trust {scene.trust}")
        check(scene.monitor_ms >= 0 and math.isfinite(scene.monitor_ms), f"frame {i}: monitor_ms")
        for c in scene.cams:
            check(math.isfinite(c.score) and 0.0 <= c.score <= 1.0, f"frame {i}: health {c.score}")
            check(c.image.shape == (PROC_H, PROC_W, 3) and c.image.dtype == np.uint8, f"frame {i}: image shape")
        if 40 <= i < 46:
            check("dead_camera" in scene.cams[1].flags and not scene.cams[1].signal, f"frame {i}: NO SIGNAL not dead")
        canvas = render(scene, state, {"fps": 30.0, "recording": True, "rec_s": 1.0})
        shapes.add(canvas.shape)
        check(canvas.dtype == np.uint8 and np.isfinite(canvas).all(), f"frame {i}: canvas")
        if i < 30:
            frames_out.append(canvas)
    check(len(shapes) == 1, f"canvas shape changed: {shapes}")
    check(len({(c, s) for c, s, _ in seen}) == 30, "corruption x severity coverage")
    check({f for _, _, f in seen} == {False, True}, "fixes off and on both exercised")
    with tempfile.TemporaryDirectory() as td:
        try:
            r = Recorder(str(Path(td) / "selftest.mp4"), (frames_out[0].shape[1], frames_out[0].shape[0]), 30.0)
            t = time.perf_counter()
            for k, fr in enumerate(frames_out):
                r.write(fr, t + k / 30.0)
            path = r.close()
            ok, n, _ = verify_video(path)
            check(ok and n >= len(frames_out), f"recording readback: ok={ok} frames={n}")
        except Exception as e:
            fails.append(f"recording failed: {e}")
    for f in fails[:20]:
        print("FAIL:", f)
    print("SELFTEST", "FAIL" if fails else "PASS", f"({len(fails)} failures)" if fails else
          "- 100 frames, every corruption, severities 1-5, fixes off and on, NO SIGNAL path, overlay, recording")
    return 1 if fails else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cams", type=int, nargs="+", help="camera indices, e.g. --cams 0 1")
    p.add_argument("--video", action="append", help="video file (repeat for a second panel)")
    p.add_argument("--images", action="append", help="folder of still images (repeatable)")
    p.add_argument("--list-cams", action="store_true", help="probe camera indices 0-5 and exit")
    p.add_argument("--size", type=parse_size, default=(1280, 720), help="requested camera size WxH (default 1280x720; "
                                                                        "falls back to 640x480)")
    p.add_argument("--record", help="record to this file from the start (mp4)")
    p.add_argument("--codec", choices=["mp4v", "mjpg"], default="mp4v", help="mjpg writes a .avi")
    p.add_argument("--log", help="CSV with per-frame, per-camera health, rules and scene trust")
    p.add_argument("--fixes", action="store_true", help="start with the three monitor fixes ON")
    p.add_argument("--fps", type=float, default=30.0, help="target loop and recording rate")
    p.add_argument("--scale", type=float, default=1.25, help="display size relative to 704x256 per camera")
    p.add_argument("--headless", action="store_true", help="no window (for tests and video-file runs)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    p.add_argument("--selftest", action="store_true", help="headless self-check with no camera, exit 0/1")
    a = p.parse_args(argv)
    try:
        cv2.setLogLevel(0)   # hide per-index probe warnings
    except Exception:
        pass
    if a.selftest:
        return selftest()
    if a.list_cams:
        list_cams(a.size)
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
