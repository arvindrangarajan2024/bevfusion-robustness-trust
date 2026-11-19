"""CPU cost of the camera-health computation per frame -> results/tables/monitor_cost.csv.

  python tools/monitor_cost.py [--runs 200] [--warmup 20]

Times health.camera_health() on one frame, fixes OFF and all ON, at 450x800 and 256x704. CPU only; this says
nothing about GPU or the full ROS pipeline. Scene-trust arithmetic is not included (it is a few float operations).
"""
import argparse
import csv
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor_ablation import build_config  # noqa: E402
from monitor_baseline import ROOT, health, synthetic_frame  # noqa: E402

SIZES = [(450, 800), (256, 704)]
REAL_SIZES = [(900, 1600), (256, 704)]
CONFIGS = {"fixes_off": (False, False, False), "fixes_all_on": (True, True, True)}


def cpu_model() -> str:
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def time_ms(img, cfg, runs: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        health.camera_health(img, cfg)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        health.camera_health(img, cfg)
        t.append((time.perf_counter() - t0) * 1000.0)
    return t


def measure(runs: int = 200, warmup: int = 20, base=None, sizes=None) -> list[dict]:
    meta = dict(cpu=cpu_model(), python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__)
    base = synthetic_frame() if base is None else base
    rows = []
    for h, w in (sizes or SIZES):
        img = base if base.shape[:2] == (h, w) else cv2.resize(base, (w, h))
        img = np.ascontiguousarray(img)
        for name, flags in CONFIGS.items():
            t = time_ms(img, build_config(*flags), runs, warmup)
            rows.append(dict(image_size=f"{h}x{w}", config=name, runs=runs, warmup=warmup,
                             median_ms=f"{statistics.median(t):.3f}",
                             p95_ms=f"{float(np.percentile(t, 95)):.3f}", **meta))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--frames", default=None, help="folder of real frames: time on the first real 1600x900 frame")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.frames:
        fd = Path(a.frames)
        first = sorted(q for q in fd.glob("*.jpg"))[0]
        rows = measure(a.runs, a.warmup, base=cv2.imread(str(first)), sizes=REAL_SIZES)
        a.out = a.out or str(ROOT / "results" / "tables" / "monitor_cost_real.csv")
    else:
        rows = measure(a.runs, a.warmup)
        a.out = a.out or str(ROOT / "results" / "tables" / "monitor_cost.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["image_size"], r["config"], "median", r["median_ms"], "ms  p95", r["p95_ms"], "ms")
    print(rows[0]["cpu"], "| python", rows[0]["python"], "| numpy", rows[0]["numpy"], "| opencv", rows[0]["opencv"])


if __name__ == "__main__":
    main()
