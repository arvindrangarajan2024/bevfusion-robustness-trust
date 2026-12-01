"""Live demo: camera(s) -> fault injector -> trust monitor -> overlay + mp4 recorder (plain Python + OpenCV, CPU only).

  python tools/live_demo.py --cams 0 1 --record demo_out.mp4      # laptop webcam + USB camera
  python tools/live_demo.py --video a.mp4 --video b.mp4           # two video panels
  python tools/live_demo.py --images some_dir                     # still images
  python tools/live_demo.py --synthetic 2                         # two moving synthetic scenes (no hardware)
  python tools/live_demo.py --cams 0 --video clip.mp4             # one real camera plus one virtual one
  python tools/live_demo.py --synthetic 2 --scenario scenarios/demo_full.json --headless --record out.mp4
  python tools/live_demo.py --preflight --cams 0 1                # READY / NOT READY check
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_id  # noqa: E402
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
        return "ALL cameras" if self.target >= self.n_cams else f"camera {self.target + 1}"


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
    elif ch in "12345":              # set severity directly (also used by scenario files)
        state.severity = int(ch)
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


def open_camera(index: int, size=(1280, 720), backends=None, fourcc: str | None = "MJPG"):
    """Try the requested size, then 640x480. MJPG is requested by default (needed for 720p+ over USB 2); pass
    fourcc="YUY2" for a camera that only does raw video (the laptop webcam), or None to leave the format alone.
    If a non-MJPG format gives no frames, MJPG is tried next. Returns (capture, (w, h), backend_name) or None."""
    if backends is None:
        backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)] if sys.platform == "win32" \
            else [("ANY", cv2.CAP_ANY)]
    sizes = [tuple(size)] + ([(640, 480)] if tuple(size) != (640, 480) else [])
    fcs = [fourcc] + (["MJPG"] if fourcc not in (None, "MJPG") else [])
    for bname, backend in backends:
        gone = False
        for fc in fcs:
            for w, h in sizes:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    gone = True                     # this backend cannot open the index at all
                    break
                if fc:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(15):                 # the first frames are often black or empty
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        return cap, (frame.shape[1], frame.shape[0]), bname
                cap.release()
            if gone:
                break
    return None


class CameraSource(FrameSource):
    """USB / built-in camera read in a background thread so the display never waits on the device.

    If the camera cannot be opened, or stops delivering frames for STALE_S seconds, read() returns None
    (NO SIGNAL) and the thread keeps trying to reopen it every 2 s."""

    def __init__(self, index: int, size=(1280, 720), backends=None, start: bool = True, fourcc: str | None = "MJPG",
                 label: str | None = None):
        self.index, self.size, self.backends, self.fourcc = index, size, backends, fourcc
        self.label = label or f"CAM {index}"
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
                    opened = open_camera(self.index, self.size, self.backends, self.fourcc)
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
    """Video file, looped. One frame per read(). `offset` (0-1) starts part-way into the clip so two panels can
    show the same clip at different times."""

    def __init__(self, path: str, offset: float = 0.0):
        self.path = str(path)
        self.label = f"VIDEO {Path(path).name}"
        self.fps = 30.0
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            print(f"WARNING: cannot open video {self.path}; this panel will show NO SIGNAL", flush=True)
            return
        f = self.cap.get(cv2.CAP_PROP_FPS)
        if f and 1.0 < f < 240.0:
            self.fps = float(f)
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if offset > 0 and n > 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(offset * n) % n)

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
    """Still images from a folder, cycled (a new image every `hold` reads, starting `offset` images in)."""

    def __init__(self, folder: str, hold: int = 30, offset: int = 0):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        self.label = f"IMAGES {Path(folder).name}"
        self.hold, self.offset, self.n, self._cache = max(1, hold), offset, 0, {}

    def read(self):
        if not self.files:
            return None
        i = (self.n // self.hold + self.offset) % len(self.files)
        self.n += 1
        if i not in self._cache:
            self._cache = {i: cv2.imread(str(self.files[i]))}
        return self._cache[i]


def _build_scene(seed: int, h: int, w: int) -> np.ndarray:
    """Wide procedural street scene (sky, buildings with windows, trees, road, lane dashes, texture). Sharp edges
    and fine detail, so blur and the sharpness rule behave like they do on a real daytime frame."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    horizon = int(h * 0.55)
    for y in range(horizon):
        t = y / horizon
        img[y, :] = (int(195 + 40 * t), int(180 + 45 * t), int(150 + 60 * t))
    x = 0
    while x < w:
        bw = int(rng.integers(90, 230))
        bh = int(rng.integers(int(h * 0.18), int(h * 0.48)))
        col = tuple(int(c) for c in rng.integers(70, 190, 3))
        y0 = horizon - bh
        cv2.rectangle(img, (x, y0), (x + bw - 3, horizon), col, -1)
        for wy in range(y0 + 12, horizon - 10, 22):
            for wx in range(x + 10, x + bw - 16, 20):
                lit = rng.random() < 0.55
                cv2.rectangle(img, (wx, wy), (wx + 10, wy + 12), (170, 215, 235) if lit else (60, 80, 90), -1)
        x += bw
    img[horizon:] = 62
    img[horizon:horizon + 22] = (150, 150, 145)
    road_y = int(h * 0.80)
    for lx in range(0, w, 90):
        cv2.rectangle(img, (lx, road_y), (lx + 45, road_y + 6), (230, 230, 230), -1)
    for _ in range(26):
        cx, cy = int(rng.integers(0, w)), horizon - int(rng.integers(5, 40))
        cv2.circle(img, (cx, cy), int(rng.integers(22, 40)), (40, int(rng.integers(100, 160)), 50), -1)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 7, (h, w, 1)), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


class SceneSource(FrameSource):
    """Moving textured street scene for --synthetic: the camera pans along a wide procedural scene while cars
    drive across it, with per-frame sensor noise. Deterministic for a given seed. No hardware, no data files."""

    def __init__(self, seed: int = 0, w: int = 800, h: int = 450, speed: int = 4, offset: float = 0.0):
        self.label = f"SYNTHETIC SCENE {seed + 1}"
        self.w, self.h, self.speed, self.fps = w, h, speed, 30.0
        pano = _build_scene(seed, h, 3200)
        self.loop = pano.shape[1]
        self.pano = np.hstack([pano, pano[:, :w]])
        rng = np.random.default_rng(1000 + seed)
        self.noise = rng.normal(0, 2.5, (8, h, w, 1)).astype(np.int16)
        self.cars = [(int(rng.integers(3, 9)), int(h * (0.70 + 0.06 * k)), int(rng.integers(60, 100)),
                      tuple(int(c) for c in rng.integers(40, 230, 3))) for k in range(3)]
        self.n = int(offset * self.loop / speed)

    def read(self):
        self.n += 1
        x = (self.n * self.speed) % self.loop
        f = np.clip(self.pano[:, x:x + self.w].astype(np.int16) + self.noise[self.n % 8], 0, 255).astype(np.uint8)
        for k, (v, y, cw, col) in enumerate(self.cars):
            cx = int((self.n * v + k * 260) % (self.w + 200)) - 100
            cv2.rectangle(f, (cx, y), (cx + cw, y + 30), col, -1)
            cv2.rectangle(f, (cx + 8, y + 5), (cx + cw - 8, y + 14), (200, 220, 230), -1)
        return f


class ThreadedSource(FrameSource):
    """Makes a virtual source (video, images, synthetic) behave like a camera: frames are produced in a background
    thread at `fps`, read() returns the newest one, and returns None (NO SIGNAL) once the source has stopped,
    stalled or raised for STALE_S seconds. It recovers by itself if the source starts delivering again."""

    def __init__(self, inner: FrameSource, fps: float = 30.0):
        self.inner, self.fps, self.label = inner, max(1.0, float(fps)), inner.label
        self._frame, self._ts, self._lock = None, 0.0, threading.Lock()
        self._stop = threading.Event()
        self.info = "starting"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        period = 1.0 / self.fps
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                fr = self.inner.read()
            except Exception as e:                      # a broken source must not kill the thread
                self.info, fr = f"error: {e}", None
            if fr is not None and getattr(fr, "size", 0):
                with self._lock:
                    self._frame, self._ts = fr, time.time()
                self.info = "ok"
            else:
                self._stop.wait(0.05)
            rest = period - (time.perf_counter() - t0)
            if rest > 0:
                self._stop.wait(rest)

    def wait_ready(self, timeout: float = 4.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self._frame is not None:
                    return True
            time.sleep(0.02)
        return False

    def read(self):
        with self._lock:
            if self._frame is None or time.time() - self._ts > STALE_S:
                return None
            return self._frame.copy()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        if not self._thread.is_alive():
            self.inner.close()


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
    """Plain stretch to 256x704 (the model-input size). Grey and BGRA frames are converted to BGR first."""
    if frame.dtype != np.uint8:                                  # 16-bit and float frames are scaled to 8 bit
        f = frame.astype(np.float32)
        top = 255.0 if frame.dtype.kind == "f" and f.max() > 1.0 else 1.0 if frame.dtype.kind == "f" else             float(np.iinfo(frame.dtype).max)
        frame = np.clip(f / top * 255.0, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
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
        proc = None
        if raw is not None and getattr(raw, "size", 0):
            try:
                proc = to_model_input(raw)
            except Exception:                              # unusable frame (odd dtype / shape): treat as no signal
                proc = None
        signal_ok = proc is not None
        if proc is None:
            proc = np.zeros((PROC_H, PROC_W, 3), np.uint8)
        hit = signal_ok and state.corruption != "none" and state.target in (i, state.n_cams)
        t0 = time.perf_counter()
        try:
            img = corruptions.apply(proc, state.corruption, state.severity) if hit else proc
            h = health.camera_health(img, cfg)
        except Exception:                                  # a frame the shared code cannot handle: no signal, no crash
            signal_ok, hit = False, False
            img = np.zeros((PROC_H, PROC_W, 3), np.uint8)
            h = health.camera_health(img, cfg)
        mon += time.perf_counter() - t0
        cams.append(CamResult(labels[i], signal_ok, img, state.corruption if hit else None, state.severity,
                              h.score, list(h.flags)))
    t0 = time.perf_counter()
    trust, untrusted = health.scene_trust([c.score for c in cams], 1.0, cfg)
    mon += time.perf_counter() - t0
    return SceneResult(cams, trust, untrusted, mon * 1000.0)


# ----------------------------------------------------------------------------------------- overlay
FONT = cv2.FONT_HERSHEY_DUPLEX
BASE_BANNER, BASE_FOOT = 132, 84    # banner / footer heights at scale 1.0 (a camera panel is 256 px tall)
FLAG_WORDS = {
    "too_dark": "too dark", "overexposed": "overexposed (too bright)", "blurry": "blurry",
    "low_contrast": "low contrast", "dead_camera": "camera dead (black frame)",
    "glare": "glare (blown-out)", "haze": "haze",
}


def flag_words(flags) -> str:
    """Fired rule names in plain words ('none' if nothing fired)."""
    return ", ".join(FLAG_WORDS.get(f, f) for f in flags) if flags else "none"


_TEXT_CACHE: dict = {}
_FIT_CACHE: dict = {}


def put_text(img, text, org, scale=0.7, color=WHITE, thick=2):
    """Text with a dark outline so it stays readable over any frame. The glyph pixels of each distinct string are
    rendered once and blitted afterwards, which keeps the overlay cheap enough for 30 fps."""
    key = (text, round(scale, 3), tuple(color), thick)
    item = _TEXT_CACHE.get(key)
    if item is None:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, thick + 3)
        pad = thick + 4
        h, w = th + base + 2 * pad, tw + 2 * pad
        outline = np.zeros((h, w), np.uint8)
        fill = np.zeros((h, w), np.uint8)
        cv2.putText(outline, text, (pad, pad + th), FONT, scale, 255, thick + 3, cv2.LINE_AA)
        cv2.putText(fill, text, (pad, pad + th), FONT, scale, 255, thick, cv2.LINE_AA)
        item = (outline > 40, fill > 40, pad, pad + th)
        if len(_TEXT_CACHE) > 3000:
            _TEXT_CACHE.clear()
        _TEXT_CACHE[key] = item
    outline, fill, ox, oy = item
    x0, y0 = int(org[0]) - ox, int(org[1]) - oy
    h, w = outline.shape
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if ix0 >= ix1 or iy0 >= iy1:
        return
    sl = (slice(iy0 - y0, iy1 - y0), slice(ix0 - x0, ix1 - x0))
    roi = img[iy0:iy1, ix0:ix1]
    roi[outline[sl]] = BLACK
    roi[fill[sl]] = color


def text_width(text: str, scale: float, thick: int) -> int:
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


def fit_text(img, text, org, max_w, scale, color=WHITE, thick=2, min_scale=0.45):
    """put_text, shrinking the font until the text fits in max_w pixels (so nothing is clipped)."""
    key = (text, max_w, round(scale, 3), thick, min_scale)
    fitted = _FIT_CACHE.get(key)
    if fitted is None:
        fitted = scale
        while fitted > min_scale and text_width(text, fitted, thick) > max_w:
            fitted -= 0.02
        if len(_FIT_CACHE) > 3000:
            _FIT_CACHE.clear()
        _FIT_CACHE[key] = fitted
    put_text(img, text, org, fitted, color, thick)


def wrap_text(img, text, org, max_w, scale, line_h, color=WHITE, thick=2, max_lines=2, min_scale=0.55):
    """Draw comma-separated text on up to `max_lines` lines, shrinking only down to min_scale (never to unreadable)."""
    parts = text.split(", ")
    sc = scale
    while True:
        lines, cur = [], ""
        for part in parts:
            trial = part if not cur else cur + ", " + part
            if cur and text_width(trial, sc, thick) > max_w:
                lines.append(cur + ",")
                cur = part
            else:
                cur = trial
        lines.append(cur)
        if len(lines) <= max_lines or sc <= min_scale:
            break
        sc -= 0.05
    for i, ln in enumerate(lines[:max_lines]):
        put_text(img, ln, (org[0], org[1] + i * line_h), sc, color, thick)


def health_color(score: float):
    return GREEN if score >= 0.7 else AMBER if score >= 0.4 else RED


def screen_size() -> tuple[int, int]:
    """Primary screen size in pixels (Windows); 1920x1080 if it cannot be read."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


def auto_scale(n_cams: int, screen: tuple[int, int] | None = None) -> float:
    """Display scale so the whole window fits on the screen (about 90% of its height)."""
    sw, sh = screen or screen_size()
    base_h = BASE_BANNER + PROC_H * n_cams + BASE_FOOT
    return round(max(min(0.90 * sh / base_h, 0.95 * sw / PROC_W, 1.6), 0.6), 2)


HELP_LINES = [
    "KEYS",
    "f fog   d dark   g glare   b blur   x drop (dead camera)   0 clear",
    "1-5 set severity   + / -  change it",
    "TAB   which camera gets the corruption (camera 1, 2, ... ALL)",
    "F or m   monitor fixes on/off   (capital F; lower-case f is fog)",
    "r record   s screenshot   h this help   q or ESC quit",
    "NOTE: the scene banner flips only at very low health (mean < 0.17).",
    "Watch the per-camera health bars: they react first.",
]


def render(scene: SceneResult, state: DemoState, stats: dict, scale: float = 1.25) -> np.ndarray:
    """Compose the demo window as one BGR array (also what gets recorded). Display only: no logic lives here."""
    s = scale

    def S(v):
        return max(1, int(round(v * s)))

    W, PH, BH, FH = S(PROC_W), S(PROC_H), S(BASE_BANNER), S(BASE_FOOT)
    canvas = np.full((BH + PH * len(scene.cams) + FH, W, 3), 24, np.uint8)

    # ---- scene banner: verdict, gauge with the 0.5 line, and how the number is really built
    canvas[:BH] = (0, 120, 0) if not scene.untrusted else (0, 0, 180)
    verdict = "UNTRUSTED" if scene.untrusted else "TRUSTED"
    put_text(canvas, f"SCENE TRUST {scene.trust:.2f}  {verdict}", (S(14), S(38)), 1.05 * s, WHITE, S(2))
    if stats.get("recording"):
        cv2.circle(canvas, (W - S(122), S(27)), S(8), (40, 40, 255), -1)
        put_text(canvas, f"REC {stats.get('rec_s', 0):.0f}s", (W - S(106), S(36)), 0.7 * s, WHITE, S(2))
    gx0, gx1, gy0, gy1 = S(14), W - S(14), S(48), S(70)

    def gx(v):                                              # the gauge shows the reachable range 0.4 .. 1.0
        return gx0 + int((gx1 - gx0) * (min(max(v, 0.4), 1.0) - 0.4) / 0.6)

    cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (35, 35, 35), -1)
    cv2.rectangle(canvas, (gx0, gy0), (gx(0.5), gy1), (30, 30, 130), -1)           # UNTRUSTED zone
    cv2.rectangle(canvas, (gx0, gy0 + S(4)), (max(gx(scene.trust), gx0 + 2), gy1 - S(4)),
                  (90, 220, 90) if not scene.untrusted else (110, 110, 255), -1)
    cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), WHITE, S(1))
    cv2.line(canvas, (gx(0.5), gy0 - S(6)), (gx(0.5), gy1 + S(6)), WHITE, S(3))
    ly = gy1 + S(20)
    put_text(canvas, "0.4", (gx0, ly), 0.5 * s, WHITE, 1)
    put_text(canvas, "0.5 = UNTRUSTED below this line", (gx(0.5) + S(8), ly), 0.5 * s, WHITE, 1)
    put_text(canvas, "1.0", (gx1 - text_width("1.0", 0.5 * s, 1), ly), 0.5 * s, WHITE, 1)
    fit_text(canvas, "scene trust = 0.6 x mean camera health + 0.4 x consistency", (S(14), S(110)), W - S(28),
             0.6 * s, (240, 240, 240), 1)
    fit_text(canvas, "consistency fixed 1.0 (no detector): flips only if mean health < 0.17",
             (S(14), S(127)), W - S(28), 0.6 * s, (240, 240, 240), 1)

    # ---- camera panels
    for i, c in enumerate(scene.cams):
        y0 = BH + i * PH
        panel = cv2.resize(c.image, (W, PH), interpolation=cv2.INTER_LINEAR) if c.signal \
            else np.full((PH, W, 3), 40, np.uint8)
        for r0, r1 in ((0, S(160)), (PH - S(46), PH)):                              # darken behind the text
            panel[r0:r1] = cv2.convertScaleAbs(panel[r0:r1], alpha=0.4)
        col = health_color(c.score)
        cv2.rectangle(panel, (0, 0), (W - 1, PH - 1), col, S(6))
        fit_text(panel, f"CAMERA {i + 1}  ({c.label if len(c.label) <= 34 else c.label[:31] + '...'})", (S(16), S(28)), W - S(32), 0.75 * s, WHITE, S(2))
        put_text(panel, "HEALTH", (S(16), S(76)), 0.7 * s, WHITE, S(2))
        put_text(panel, f"{c.score:.2f}", (S(120), S(78)), 1.3 * s, col, S(3))
        bx0, bx1, by0, by1 = S(270), W - S(24), S(48), S(82)
        cv2.rectangle(panel, (bx0, by0), (bx1, by1), (20, 20, 20), -1)
        cv2.rectangle(panel, (bx0, by0), (bx0 + max(2, int((bx1 - bx0) * min(max(c.score, 0.0), 1.0))), by1), col, -1)
        cv2.rectangle(panel, (bx0, by0), (bx1, by1), WHITE, S(2))
        wrap_text(panel, "Rules fired: " + flag_words(c.flags), (S(16), S(120)), W - S(32), 0.8 * s, S(30),
                  AMBER if c.flags else (215, 215, 215), S(2))
        if not c.signal:
            msg = "NO SIGNAL"
            put_text(panel, msg, ((W - text_width(msg, 1.8 * s, S(3))) // 2, PH // 2 + S(40)), 1.8 * s, RED, S(3))
            tag, tcol = "NO SIGNAL (scored as a dead camera)", RED
        elif c.applied:
            tag = f"INJECTED: {c.applied}" + ("" if c.applied == "drop" else f" (severity {c.severity})")
            tcol = ORANGE
        elif is_virtual_label(c.label):
            tag, tcol = "VIRTUAL SOURCE (not a live camera)", AMBER
        else:
            tag, tcol = "REAL CAMERA", GREEN
        fit_text(panel, tag, (S(16), PH - S(14)), W - S(32), 0.95 * s, tcol, S(2))
        canvas[y0:y0 + PH] = panel

    # ---- footer
    y = BH + PH * len(scene.cams)
    canvas[y:] = (16, 16, 16)
    fit_text(canvas, f"FPS {stats.get('fps', 0):.0f}  |  monitor {scene.monitor_ms:.1f} ms/frame  |  "
                     f"fixes {'ON' if state.fixes else 'OFF'}  |  model input {PROC_H}x{PROC_W}",
             (S(12), y + S(28)), W - S(24), 0.62 * s, WHITE, 1)
    inj = "injecting: nothing (real cameras)" if state.corruption == "none" else \
        f"injecting: {state.corruption}" + ("" if state.corruption == "drop" else f" severity {state.severity}") + \
        f" -> {state.target_label()}"
    if stats.get("scenario"):
        inj += f"   [{stats['scenario']}]"
    fit_text(canvas, inj, (S(12), y + S(54)), W - S(24), 0.62 * s, (230, 230, 230), 1)
    fit_text(canvas, "UNCALIBRATED THRESHOLDS  |  detection consistency fixed 1.0  |  h = keys",
             (S(12), y + S(78)), W - S(24), 0.62 * s, ORANGE, 1)

    if state.show_help:
        overlay = canvas.copy()
        bh = S(46) * len(HELP_LINES) + S(20)
        cv2.rectangle(overlay, (S(16), BH + S(10)), (W - S(16), BH + S(10) + bh), BLACK, -1)
        canvas = cv2.addWeighted(overlay, 0.93, canvas, 0.07, 0)
        for j, line in enumerate(HELP_LINES):
            fit_text(canvas, line, (S(30), BH + S(10) + S(40) + S(46) * j), W - S(60), 0.7 * s,
                     AMBER if j in (0, 6, 7) else WHITE, S(2) if j in (0, 6, 7) else S(1) + 1)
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
              "untrusted", "fixes", "t_s", "phase"]

    def __init__(self, path: str):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.FIELDS)
        self.last = time.time()

    def write(self, frame_no: int, scene: SceneResult, state: DemoState, t_s: float = 0.0, phase: str = ""):
        ts = datetime.now().isoformat(timespec="milliseconds")
        for c in scene.cams:
            corr = c.applied or ("no_signal" if not c.signal else "real")
            self.w.writerow([ts, frame_no, c.label, corr, c.severity if c.applied else "", f"{c.score:.4f}",
                             "|".join(c.flags), f"{scene.trust:.4f}", int(scene.untrusted), int(state.fixes),
                             f"{t_s:.3f}", phase])
        if time.time() - self.last > 2.0:
            self.f.flush()
            self.last = time.time()

    def close(self):
        self.f.close()


# ----------------------------------------------------------------------------------------- scenario
class Scenario:
    """Timed key events. JSON: {"name": ..., "duration": 90, "events": [{"t": 6.0, "key": "d", "target": "all",
    "severity": 2, "fixes": false, "phase": "dark2"}, ...]}. `t` is in seconds, `key` is any demo key, `target` is
    "all" or a 1-based camera number, `severity` and `fixes` set those directly, `phase` labels the log."""
    ALLOWED = {"t", "key", "target", "severity", "fixes", "phase", "note"}

    def __init__(self, events: list, duration: float, name: str = "scenario"):
        self.events, self.duration, self.name = events, float(duration), name
        self.reset()

    def reset(self):
        self._i, self.phase = 0, ""

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        if not isinstance(d, dict) or not isinstance(d.get("events"), list):
            raise ValueError("a scenario needs an 'events' list")
        last, events = 0.0, []
        for i, e in enumerate(d["events"]):
            if not isinstance(e, dict):
                raise ValueError(f"event {i}: must be an object")
            extra = set(e) - cls.ALLOWED
            if extra:
                raise ValueError(f"event {i}: unknown field(s) {sorted(extra)}")
            t = e.get("t")
            if isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0:
                raise ValueError(f"event {i}: 't' must be a number >= 0")
            if t < last:
                raise ValueError(f"event {i}: events must be in time order")
            key = e.get("key")
            if key is not None and not (isinstance(key, str) and len(key) == 1):
                raise ValueError(f"event {i}: 'key' must be one character")
            tg = e.get("target")
            if tg is not None and tg != "all" and (isinstance(tg, bool) or not isinstance(tg, int) or tg < 1):
                raise ValueError(f"event {i}: 'target' must be \"all\" or a camera number >= 1")
            sev = e.get("severity")
            if sev is not None and (isinstance(sev, bool) or sev not in (1, 2, 3, 4, 5)):
                raise ValueError(f"event {i}: 'severity' must be 1-5")
            if e.get("fixes") is not None and not isinstance(e["fixes"], bool):
                raise ValueError(f"event {i}: 'fixes' must be true or false")
            events.append(dict(e))
            last = float(t)
        duration = d.get("duration", last + 5.0)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
            raise ValueError("'duration' must be a positive number of seconds")
        return cls(events, duration, str(d.get("name", "scenario")))

    @classmethod
    def load(cls, path: str) -> "Scenario":
        import json
        with open(path, encoding="utf8") as f:
            return cls.from_dict(json.load(f))

    def due(self, t: float) -> list:
        """Events whose time has come (each is returned once)."""
        out = []
        while self._i < len(self.events) and self.events[self._i]["t"] <= t:
            out.append(self.events[self._i])
            self._i += 1
        return out

    def apply(self, ev: dict, state: DemoState) -> str | None:
        """Apply one event to the demo state exactly as the keys would. Returns 'record'/'screenshot'/'quit'/None."""
        if ev.get("target") is not None:
            state.target = state.n_cams if ev["target"] == "all" else min(int(ev["target"]), state.n_cams) - 1
        if ev.get("severity") is not None:
            state.severity = int(ev["severity"])
        if ev.get("fixes") is not None:
            state.fixes = bool(ev["fixes"])
        if ev.get("phase"):
            self.phase = ev["phase"]
        return handle_key(state, ord(ev["key"])) if ev.get("key") else None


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


def is_virtual_label(label: str) -> bool:
    """Panels fed by a video file, an image folder or a synthetic scene must not claim to be a REAL CAMERA."""
    return label.upper().startswith(("VIRTUAL", "VIDEO ", "IMAGES ", "SYNTHETIC"))


CONFIG_LOCAL = ROOT / "configs" / "demo_cameras.local.json"
ROLE_NAMES = (("laptop", "LAPTOP WEBCAM"), ("emeet", "EMEET C960"))


def backends_for(name: str):
    if sys.platform != "win32":
        return None
    order = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    return sorted(order, key=lambda b: b[0] != name)


def build_auto_sources(args, threaded: bool = True, identify_fn=None) -> list[FrameSource]:
    """Identify the laptop webcam and the EMEET by capability (not by index), print which index is which, and open
    them with their own formats (laptop YUY2, EMEET MJPG, 1280x720 by default; see configs/demo_cameras.local.json).
    A camera that is not found is replaced by a virtual source that says so on screen."""
    identify_fn = identify_fn or camera_id.identify
    cfg_path = args.cam_config or (CONFIG_LOCAL if CONFIG_LOCAL.exists() else None)
    prof = camera_id.load_profile(cfg_path)
    print(f"camera profile: {prof['source'] or 'none (built-in defaults)'}", flush=True)
    sel = identify_fn(args.laptop_index, args.emeet_index)
    if sel.names is not None:
        print("Windows cameras: " + (", ".join(sel.names) or "none"), flush=True)
    for note in sel.notes:
        print("  " + note, flush=True)
    for role, idx in (("laptop", sel.laptop), ("emeet", sel.emeet)):
        was = prof["indices"].get(role)
        if idx is not None and was is not None and was != idx:
            print(f"  note: {role} was index {was} when the profile was written, it is index {idx} now (using {idx})",
                  flush=True)
    srcs: list[FrameSource] = []
    for k, (role, nice) in enumerate(ROLE_NAMES):
        idx = sel.laptop if role == "laptop" else sel.emeet
        rc = prof["roles"][role]
        size = tuple(args.size) if tuple(args.size) != (1280, 720) else tuple(rc["size"])
        if idx is not None:
            print(f"camera {k + 1} = {nice} -> index {idx}, request {rc['fourcc']} {size[0]}x{size[1]}", flush=True)
            srcs.append(CameraSource(idx, size, backends_for(rc["backend"]), fourcc=rc["fourcc"], label=f"{nice} #{idx}"))
        else:
            print(f"camera {k + 1} = {nice} NOT FOUND -> using a virtual synthetic source in its place", flush=True)
            v = SceneSource(seed=k, offset=0.5 * k)
            v = ThreadedSource(v, args.fps) if threaded else v
            v.label = f"VIRTUAL: {nice} NOT FOUND"
            srcs.append(v)
    return srcs


def build_sources(args, threaded: bool = True) -> list[FrameSource]:
    """Real cameras first (--cams), then virtual ones (--video, --images, --synthetic), so one real camera plus
    one virtual one works: --cams 0 --video clip.mp4. Virtual sources are wrapped in a thread so they behave like
    cameras (newest frame, NO SIGNAL when they stop). The same clip or folder given twice starts at a different
    point for the second panel."""
    if getattr(args, "auto_cams", False):
        return build_auto_sources(args, threaded)
    srcs: list[FrameSource] = [CameraSource(i, args.size) for i in (args.cams or [])]
    virt: list[FrameSource] = []
    vids = args.video or []
    for k, pth in enumerate(vids):
        virt.append(VideoSource(pth, vids[:k].count(pth) / vids.count(pth)))
    imgs = args.images or []
    for k, d in enumerate(imgs):
        v = ImageDirSource(d, args.image_hold)
        v.offset = (imgs[:k].count(d) * max(1, len(v.files))) // max(1, imgs.count(d))
        virt.append(v)
    n_syn = args.synthetic or 0
    for k in range(n_syn):
        virt.append(SceneSource(seed=k, offset=k / max(1, n_syn)))
    if threaded:
        virt = [ThreadedSource(v, getattr(v, "fps", args.fps)) for v in virt]
    srcs += virt
    return srcs or [CameraSource(0, args.size)]


# ----------------------------------------------------------------------------------------- main loop
def safe_read(src: FrameSource):
    try:
        return src.read()
    except Exception:
        return None


def run(args, sources: list[FrameSource] | None = None, on_frame=None, stats_out: dict | None = None) -> int:
    """Main loop. `on_frame(n, t_s, scene, state, canvas, phase)` is called once per frame (used by the e2e tool);
    `stats_out` receives frames, wall time, loop fps and the per-frame monitor times."""
    cfg_off, cfg_on = load_cfgs()
    scenario = Scenario.load(args.scenario) if args.scenario else None
    virtual = scenario is not None and args.headless and not args.realtime     # virtual clock: no pacing, exact frames
    sources = sources or build_sources(args, threaded=not virtual)
    labels = [s.label for s in sources]
    state = DemoState(n_cams=len(sources), fixes=args.fixes)
    scale = args.scale if isinstance(args.scale, (int, float)) else auto_scale(len(sources), args.screen)
    canvas0 = render(process([None] * len(sources), labels, state, cfg_off, cfg_on), state, {}, scale)
    size = (canvas0.shape[1], canvas0.shape[0])
    rec = RecordingManager(args.record, size, args.fps, args.codec)
    log = DemoLog(args.log) if args.log else None
    atexit.register(rec.stop)

    def _raise_interrupt(*_):
        raise KeyboardInterrupt()

    for sig in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            try:
                signal.signal(getattr(signal, sig), _raise_interrupt)
            except Exception:
                pass

    shown, n, fps, code = False, 0, 0.0, 0
    monitor_ms: list[float] = []
    t_start = t_prev = time.perf_counter()
    try:
        for s in sources:
            if hasattr(s, "wait_ready") and not s.wait_ready():
                print(f"{s.label}: no frames after 4 s ({getattr(s, 'info', '')}); it will show NO SIGNAL until it "
                      "appears", flush=True)
        if args.record:
            rec.start()
        t_start = t_prev = time.perf_counter()
        while True:
            t0 = time.perf_counter()
            t_sc = (n / args.fps if virtual else t0 - t_start) * args.scenario_speed
            actions = []
            if scenario:
                if t_sc >= scenario.duration:
                    break
                actions += [scenario.apply(ev, state) for ev in scenario.due(t_sc)]
            scene = process([safe_read(s) for s in sources], labels, state, cfg_off, cfg_on)
            stats = {"fps": args.fps if virtual else fps, "recording": rec.recording,
                     "rec_s": rec.rec.elapsed(n / args.fps if virtual else None) if rec.rec else 0.0}
            if scenario:
                stats["scenario"] = f"{scenario.name} {t_sc:.0f}/{scenario.duration:.0f}s" + \
                    (f" {scenario.phase}" if scenario.phase else "")
            canvas = render(scene, state, stats, scale)
            if rec.rec:
                rec.rec.write(canvas, n / args.fps if virtual else None)
            if log:
                log.write(n, scene, state, t_sc, scenario.phase if scenario else "")
            if on_frame:
                on_frame(n, t_sc, scene, state, canvas, scenario.phase if scenario else "")
            monitor_ms.append(scene.monitor_ms)
            n += 1
            if not args.headless:
                try:
                    cv2.imshow(WINDOW, canvas)
                except cv2.error as e:
                    print("cannot open a window: this OpenCV build has no GUI (opencv-python-headless wins over "
                          "opencv-python). Fix: pip uninstall -y opencv-python-headless opencv-python && "
                          "pip install opencv-python==4.11.0.86", e, flush=True)
                    code = 1
                    break
                shown = True
                actions.append(handle_key(state, cv2.waitKey(1)))
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        actions.append("quit")
                except cv2.error:
                    actions.append("quit")
            if "quit" in actions or (args.max_frames and n >= args.max_frames):
                break
            if "record" in actions:
                rec.stop() if rec.recording else rec.start()
            if "screenshot" in actions:
                Path("demo_shots").mkdir(exist_ok=True)
                p = f"demo_shots/shot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(p, canvas)
                print("screenshot", p, flush=True)
            if not virtual:
                wait = 1.0 / args.fps - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(wait)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
    except KeyboardInterrupt:
        print("interrupted, finalizing", flush=True)
    except RuntimeError as e:                                   # e.g. no video writer could be opened
        print("error:", e, flush=True)
        code = 1
    finally:
        rec.stop()
        for s in sources:
            try:
                s.close()
            except Exception:
                pass
        if log:
            log.close()
        if shown:
            cv2.destroyAllWindows()
        wall = max(time.perf_counter() - t_start, 1e-9)
        if stats_out is not None:
            stats_out.update(frames=n, wall_s=wall, loop_fps=n / wall, monitor_ms=monitor_ms, saved=list(rec.saved))
    ok = all(verify_video(p)[0] for p in rec.saved)
    return code or (0 if ok else 1)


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


# ----------------------------------------------------------------------------------------- preflight
def _test_recording(codec: str, seconds: float = 3.0, fps: float = 30.0) -> tuple[bool, int, int, str]:
    """Record `seconds` of the real overlay in real time, read it back and count the frames."""
    cfg_off, cfg_on = load_cfgs()
    srcs = [SceneSource(0), SceneSource(1)]
    state = DemoState(n_cams=2)
    with tempfile.TemporaryDirectory() as td:
        first = render(process([x.read() for x in srcs], ["a", "b"], state, cfg_off, cfg_on), state, {})
        rec = Recorder(str(Path(td) / "preflight.mp4"), (first.shape[1], first.shape[0]), fps, codec)
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            scene = process([x.read() for x in srcs], ["a", "b"], state, cfg_off, cfg_on)
            rec.write(render(scene, state, {"fps": fps, "recording": True, "rec_s": rec.elapsed()}))
            time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))
        used = rec.codec
        path = rec.close()
        ok, n, _ = verify_video(path)
    return ok, n, int(seconds * fps), used


def preflight(args) -> int:
    """PASS / FAIL for everything the demo needs, then READY or NOT READY with the fix for each failure."""
    rows = []

    def add(name, status, detail, fix=""):
        rows.append((name, status, detail, fix))
        print(f"[{status}] {name}: {detail}", flush=True)
        if fix and status != "PASS":
            print(f"        fix: {fix}", flush=True)

    v = sys.version_info
    add("python", "PASS" if v >= (3, 9) else "FAIL", f"{v.major}.{v.minor}.{v.micro}", "install Python 3.9 or newer")
    add("packages", "PASS", f"opencv {cv2.__version__}, numpy {np.__version__}, pyyaml {yaml.__version__}")
    info = cv2.getBuildInformation().splitlines()
    gui = next((ln.split(":", 1)[1].strip() for ln in info if ln.strip().startswith("GUI:")), "")
    add("window support", "PASS" if gui and gui.upper() != "NONE" else "FAIL",
        f"OpenCV GUI backend: {gui or 'none'}",
        "pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python==4.11.0.86")
    ff = next((ln for ln in info if ln.strip().startswith("FFMPEG:")), "")
    add("video writer", "PASS" if "YES" in ff else "WARN", "FFMPEG backend " + ("available" if "YES" in ff else "missing"),
        "reinstall opencv-python (the wheel includes ffmpeg); mjpg .avi may still work")
    cfgs_ok = all((ROOT / "configs" / f).exists() for f in ("monitor.yaml", "monitor_fixes.yaml"))
    add("monitor configs", "PASS" if cfgs_ok else "FAIL", "configs/monitor.yaml and monitor_fixes.yaml",
        "run from a full checkout of the repo")
    try:
        with tempfile.NamedTemporaryFile(dir=".", prefix="preflight_", suffix=".tmp"):
            pass
        add("output folder writable", "PASS", str(Path(".").resolve()))
    except Exception as e:
        add("output folder writable", "FAIL", str(e), "run from a folder you can write to (demo_out.mp4 is saved there)")

    if getattr(args, "auto_cams", False):
        sel = camera_id.identify(args.laptop_index, args.emeet_index)
        add("Windows camera names", "PASS" if sel.names else "WARN", ", ".join(sel.names or []) or "unavailable",
            "informational only; identification uses the capability probe")
        add("laptop webcam found", "PASS" if sel.laptop is not None else "WARN",
            f"index {sel.laptop}" if sel.laptop is not None else "not found (a virtual source will take its place)",
            "check the built-in camera is enabled and not used by another app")
        add("EMEET found", "PASS" if sel.emeet is not None else "WARN",
            f"index {sel.emeet}" if sel.emeet is not None else "not found (a virtual source will take its place)",
            "plug in the EMEET, close the EMEET software / Teams / Zoom, try a direct USB port")
        for note in sel.notes:
            print("        " + note, flush=True)
        args.cams = [i for i in (sel.laptop, sel.emeet) if i is not None]
    print("probing camera indices 0-5 ...", flush=True)
    found = [(i, ln) for i, ln in list_cams(args.size) if "OPEN" in ln]
    add("cameras found", "PASS" if found else "WARN", ", ".join(f"{i}" for i, _ in found) or "none",
        "plug in the camera, close apps that use it (EMEET software, Teams, Zoom, Camera app); virtual sources still work")
    for idx in args.cams or []:
        r = open_camera(idx, args.size)
        if r is None:
            add(f"camera {idx} opens", "FAIL", "cannot open",
                "wrong index (see 'cameras found'), another app is using it, or try another USB port")
        else:
            cap, (w, h), bname = r
            cap.release()
            want = "x".join(map(str, args.size))
            add(f"camera {idx} opens", "PASS", f"{w}x{h} via {bname}" +
                ("" if (w, h) == tuple(args.size) else f" (requested {want}, fell back / camera gave this size)"))
    if not args.cams:
        add("requested cameras", "PASS", "none requested (virtual sources only); pass --cams 0 1 to test cameras")

    for codec, label in (("mp4v", "mp4"), ("mjpg", "mjpg avi")):
        try:
            ok, n, want, used = _test_recording(codec)
            good = ok and n >= 0.8 * want
            add(f"3 s test recording ({label})", "PASS" if good else "FAIL", f"read back {n} frames (expected about {want}, "
                f"codec {used})", "reinstall opencv-python; try --codec mjpg")
        except Exception as e:
            add(f"3 s test recording ({label})", "FAIL", str(e), "check disk space and write permission; try --codec mjpg")

    cfg_off, cfg_on = load_cfgs()
    srcs = [SceneSource(0), SceneSource(1)]
    state = DemoState(n_cams=2)
    ms = []
    for _ in range(60):
        ms.append(process([x.read() for x in srcs], ["a", "b"], state, cfg_off, cfg_on).monitor_ms)
    med, p95 = float(np.median(ms)), float(np.percentile(ms, 95))
    add("monitor time per frame", "PASS" if med < 25 else "WARN" if med < 50 else "FAIL",
        f"median {med:.1f} ms, p95 {p95:.1f} ms (2 cameras at {PROC_H}x{PROC_W}, CPU)",
        "close other heavy programs; the monitor needs well under 33 ms per frame for 30 fps")

    bad = [r for r in rows if r[1] == "FAIL"]
    print()
    if bad:
        print("NOT READY. Fix:")
        for name, _, detail, fix in bad:
            print(f"  - {name}: {fix}")
    else:
        print("READY" + (" (with warnings above)" if any(r[1] == "WARN" for r in rows) else ""))
        print("Not checked here (needs you at the machine): the window and keys, recording from a live camera.")
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------- entry point
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cams", type=int, nargs="+", help="camera indices, e.g. --cams 0 1")
    p.add_argument("--auto-cams", action="store_true", help="find the laptop webcam and the EMEET by capability (survives "
                   "index swaps), print which is which; a missing camera becomes a labelled virtual source")
    p.add_argument("--laptop-index", type=int, default=None, help="with --auto-cams: force the laptop webcam index (-1 = pretend it is absent)")
    p.add_argument("--emeet-index", type=int, default=None, help="with --auto-cams: force the EMEET index (-1 = pretend it is absent, tests the fallback)")
    p.add_argument("--cam-config", default=None, help="camera settings JSON (default configs/demo_cameras.local.json if present)")
    p.add_argument("--video", action="append", help="video file (repeat for a second panel; the same clip twice "
                                                    "starts the second panel half way in)")
    p.add_argument("--images", action="append", help="folder of still images, e.g. data/frames (repeatable)")
    p.add_argument("--image-hold", type=int, default=30, help="reads per image for --images (default 30)")
    p.add_argument("--synthetic", type=int, nargs="?", const=2, default=None, metavar="N",
                   help="N moving synthetic street-scene panels (default 2); no hardware or data needed")
    p.add_argument("--scenario", help="JSON file of timed key events (see scenarios/demo_full.json)")
    p.add_argument("--scenario-speed", type=float, default=1.0, help="play the scenario this many times faster")
    p.add_argument("--realtime", action="store_true", help="headless scenario at real speed (default: as fast as possible)")
    p.add_argument("--list-cams", action="store_true", help="probe camera indices 0-5 and exit")
    p.add_argument("--preflight", action="store_true", help="check everything the demo needs, then READY / NOT READY")
    p.add_argument("--size", type=parse_size, default=(1280, 720), help="requested camera size WxH (default 1280x720; "
                                                                        "falls back to 640x480)")
    p.add_argument("--record", help="record to this file from the start (mp4)")
    p.add_argument("--codec", choices=["mp4v", "mjpg"], default="mp4v", help="mjpg writes a .avi")
    p.add_argument("--log", help="CSV with per-frame, per-camera health, rules and scene trust")
    p.add_argument("--fixes", action="store_true", help="start with the three monitor fixes ON")
    p.add_argument("--fps", type=float, default=30.0, help="target loop and recording rate")
    p.add_argument("--scale", default="auto", help="'auto' (fit the screen) or a number; 1.0 = 704x256 per camera")
    p.add_argument("--screen", type=parse_size, default=None, help="screen size WxH for --scale auto (default: detect)")
    p.add_argument("--headless", action="store_true", help="no window (for tests and video-file runs)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    p.add_argument("--selftest", action="store_true", help="headless self-check with no camera, exit 0/1")
    a = p.parse_args(argv)
    if a.scale != "auto":
        try:
            a.scale = float(a.scale)
        except ValueError:
            p.error("--scale must be 'auto' or a number")
        if not 0.2 <= a.scale <= 4.0:
            p.error("--scale must be between 0.2 and 4")
    if a.auto_cams and a.cams:
        p.error("use either --auto-cams or --cams, not both")
    if a.fps <= 0 or a.scenario_speed <= 0:
        p.error("--fps and --scenario-speed must be positive")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        cv2.setLogLevel(0)   # hide per-index probe warnings
    except Exception:
        pass
    if a.selftest:
        return selftest()
    if a.list_cams:
        list_cams(a.size)
        return 0
    if a.preflight:
        return preflight(a)
    if a.scale == "auto" and not a.headless:
        a.screen = a.screen or screen_size()
    try:
        return run(a)
    except (ValueError, OSError) as e:                          # bad scenario file etc.
        print("error:", e, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
