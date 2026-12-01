"""Work out which USB camera index is the laptop webcam and which is the EMEET C960, so the demo survives a reboot
or a replug that swaps indices.

How: each index is probed with a request for MJPG 1920x1080. The EMEET delivers it; the built-in laptop webcam
(YUY2 only on this machine) does not. Windows device names (Get-PnpDevice -Class Camera) are used as a cross-check
and for clear messages. Overrides (--laptop-index / --emeet-index) always win.

The decision is a pure function (`classify`) so it is tested without hardware.
"""
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2

PROBE_INDICES = range(0, 5)
FULL_HD = (1920, 1080)

# what the demo requests from each camera (confirmed on this machine; see docs/DEMO.md)
DEFAULT_ROLES = {
    "laptop": {"fourcc": "YUY2", "size": [1280, 720], "backend": "DSHOW"},
    "emeet": {"fourcc": "MJPG", "size": [1280, 720], "backend": "DSHOW"},
}


@dataclass
class Probe:
    index: int
    delivered: tuple | None = None          # (w, h) of a real frame after asking for MJPG 1920x1080; None = no frames

    @property
    def opens(self) -> bool:
        return self.delivered is not None

    @property
    def mjpg_1080(self) -> bool:
        return tuple(self.delivered or ()) == FULL_HD


@dataclass
class Selection:
    laptop: int | None = None
    emeet: int | None = None
    notes: list = field(default_factory=list)
    names: list | None = None               # Windows device names, or None if unavailable

    @property
    def complete(self) -> bool:
        return self.laptop is not None and self.emeet is not None


def probe_index(index: int, backend: int | None = None) -> Probe:
    """Open `index` briefly, ask for MJPG 1920x1080 and report what size actually arrives."""
    if backend is None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    try:
        if not cap.isOpened():
            return Probe(index)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FULL_HD[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FULL_HD[1])
        for _ in range(20):
            ok, fr = cap.read()
            if ok and fr is not None and fr.size:
                return Probe(index, (fr.shape[1], fr.shape[0]))
        return Probe(index)
    finally:
        cap.release()


def windows_camera_names(timeout: float = 15.0) -> list | None:
    """Friendly names of the connected cameras, or None when not on Windows / PowerShell fails."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              "Get-PnpDevice -Class Camera -Status OK | ForEach-Object { $_.FriendlyName }"],
                             capture_output=True, text=True, timeout=timeout)
        names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        return names if out.returncode == 0 else None
    except Exception:
        return None


def classify(probes: dict, names: list | None = None, laptop_index: int | None = None,
             emeet_index: int | None = None) -> Selection:
    """probes: {index: Probe} for every index that was tried. Returns which index is which (None = not found)."""
    sel = Selection(names=names)
    opened = sorted(i for i, p in probes.items() if p.opens)
    name_says_emeet = any("emeet" in n.lower() for n in (names or []))

    if emeet_index is not None and emeet_index < 0:
        sel.notes.append("EMEET hidden by --emeet-index -1 (treated as absent)")
    elif emeet_index is not None:
        sel.emeet = emeet_index
        sel.notes.append(f"EMEET index {emeet_index} given by --emeet-index")
    else:
        hd = [i for i in opened if probes[i].mjpg_1080 and i != laptop_index]
        if len(hd) == 1:
            sel.emeet = hd[0]
            sel.notes.append(f"index {hd[0]} accepts MJPG 1920x1080 -> EMEET")
        elif len(hd) > 1:
            sel.emeet = hd[-1]
            sel.notes.append(f"indices {hd} all accept MJPG 1080p; guessed the highest ({hd[-1]}) is the EMEET. "
                             "Use --emeet-index N if wrong")
        elif name_says_emeet:
            sel.notes.append("Windows lists an EMEET camera but no index delivered MJPG 1920x1080: close the EMEET "
                             "software, Teams/Zoom/Camera app, try another USB port, or pass --emeet-index N")
        else:
            sel.notes.append("no camera accepted MJPG 1920x1080 and Windows lists no EMEET: EMEET not found")

    if laptop_index is not None and laptop_index < 0:
        sel.notes.append("laptop webcam hidden by --laptop-index -1 (treated as absent)")
    elif laptop_index is not None:
        sel.laptop = laptop_index
        sel.notes.append(f"laptop webcam index {laptop_index} given by --laptop-index")
    else:
        rest = [i for i in opened if i != sel.emeet]
        if rest:
            sel.laptop = rest[0]
            sel.notes.append(f"index {rest[0]} is the other camera -> laptop webcam")
        else:
            sel.notes.append("no second camera opened: laptop webcam not found")
    if names is not None and sel.complete and len(names) < 2:
        sel.notes.append(f"warning: Windows lists only {len(names)} camera(s): {names}")
    return sel


def identify(laptop_index: int | None = None, emeet_index: int | None = None, probe=probe_index,
             names_fn=windows_camera_names, indices=PROBE_INDICES) -> Selection:
    """Probe the indices (unless both are given by the user) and classify them."""
    probes = {}
    if laptop_index is None or emeet_index is None:
        for i in indices:
            if i in (laptop_index, emeet_index):
                continue
            probes[i] = probe(i)
    return classify(probes, names_fn(), laptop_index, emeet_index)


def load_profile(path) -> dict:
    """Camera settings per role from a JSON file (configs/demo_cameras.local.json). Missing file -> defaults.
    Unknown keys are ignored; values are validated. The indices stored in the file are informational only: the live
    identification decides which index is which."""
    roles = {k: dict(v) for k, v in DEFAULT_ROLES.items()}
    p = Path(path) if path else None
    if not p or not p.exists():
        return {"roles": roles, "indices": {}, "source": None}
    data = json.loads(p.read_text(encoding="utf8"))
    for role in roles:
        got = data.get(role) or {}
        if "fourcc" in got:
            fc = str(got["fourcc"]).upper()
            if len(fc) != 4:
                raise ValueError(f"{p}: {role}.fourcc must be 4 characters, got {fc!r}")
            roles[role]["fourcc"] = fc
        if "size" in got:
            w, h = (int(x) for x in got["size"])
            if w <= 0 or h <= 0:
                raise ValueError(f"{p}: {role}.size must be positive")
            roles[role]["size"] = [w, h]
        if got.get("backend") in ("DSHOW", "MSMF"):
            roles[role]["backend"] = got["backend"]
    idx = {r: (data.get(r) or {}).get("index") for r in roles}
    return {"roles": roles, "indices": idx, "source": str(p)}
