"""Latency and resource profiling per modality (laptop vs. HPC).

  python eval/profile_latency.py --modality camera lidar fused --frames 200 --warmup 20 \
      --tag laptop --out results/profiling

Measures per-frame inference latency (mean, p50, p95, p99), peak GPU memory and mean GPU
power (via nvidia-smi, if available). Writes results/profiling/<tag>.csv.

Use the same --frames and --warmup on both machines so the numbers are comparable.
"""
from __future__ import annotations

import argparse
import csv
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Import the shared model wrapper without needing the ROS 2 workspace built.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "bev_perception"))


class PowerSampler:
    """Sample GPU power draw with nvidia-smi in a background thread."""

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = shutil.which("nvidia-smi") is not None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", "0"],
                                     capture_output=True, text=True, timeout=2).stdout.strip()
                self.samples.append(float(out.splitlines()[0]))
            except (ValueError, IndexError, subprocess.SubprocessError):
                pass
            time.sleep(self.interval_s)

    def __enter__(self):
        if self.available:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.available:
            self._thread.join(timeout=2)

    @property
    def mean_w(self) -> float:
        return float(np.mean(self.samples)) if self.samples else float("nan")


def load_frames(args):
    """Yield FrameInput objects from nuScenes.

    TODO(Arvind): reuse the loader written for evaluate_modalities.py so both scripts
    read identical frames.
    """
    raise NotImplementedError


def profile(modality: str, args) -> dict:
    import torch

    from bev_perception.model_wrapper import BEVFusionModel

    model = BEVFusionModel(modality)
    frames = list(load_frames(args))
    for f in frames[: args.warmup]:
        model.infer(f)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    with PowerSampler() as power:
        for f in frames[args.warmup: args.warmup + args.frames]:
            t0 = time.perf_counter()
            model.infer(f)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    t = np.asarray(times)
    return {
        "modality": modality,
        "frames": len(t),
        "mean_ms": t.mean(), "p50_ms": np.percentile(t, 50),
        "p95_ms": np.percentile(t, 95), "p99_ms": np.percentile(t, 99),
        "fps": 1000.0 / t.mean(),
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "mean_power_w": power.mean_w,
        "gpu": torch.cuda.get_device_name(0),
        "host": platform.node(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["camera", "lidar", "fused"])
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--tag", required=True, help="machine label, e.g. laptop or hpc")
    p.add_argument("--out", default="results/profiling")
    args = p.parse_args()

    rows = [profile(m, args) for m in args.modality]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.tag}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['modality']:6s} {r['mean_ms']:7.1f} ms  p95 {r['p95_ms']:7.1f} ms  "
              f"{r['peak_mem_mb']:7.0f} MB  {r['mean_power_w']:.0f} W")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
