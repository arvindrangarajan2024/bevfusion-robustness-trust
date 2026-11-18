"""Latency and resource profiling per modality (HPC3 vs. laptop), mmdetection3d v1.4 BEVFusion.

Run from inside the mmdetection3d v1.4.0 checkout (same setup as the attack sweep):

  cd /data/cmpe249-fa26/students/$USER/mmdetection3d
  export PYTHONPATH=$PWD:$PYTHONPATH
  python /path/to/repo/eval/profile_latency.py --modality camera lidar fused \
      --frames 200 --warmup 20 --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt \
      --tag hpc3 --out /path/to/repo/results/profiling

Use the same --frames and --warmup on every machine so the numbers compare. For the
laptop row, run the same command on a laptop GPU with mmdet3d installed and --tag laptop.

Per modality it records end-to-end latency (data preprocessor + model forward; data
loading excluded), split into preprocess and forward, as mean/p50/p95/p99, plus FPS,
peak GPU memory and mean GPU power (via nvidia-smi, if available).
Writes <out>/<tag>.csv.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_common as hc  # noqa: E402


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


def profile(modality: str, args) -> dict:
    import torch

    cfg, model = hc.build_model(modality, args.ckpt_dir)
    n_total = args.warmup + args.frames
    idx = hc.select_indices(hc.all_sample_tokens(cfg), None, None, n_total)
    _, loader, _ = hc.build_subset_loader(cfg, idx, args.workers)
    batches = list(loader)  # load up front so disk I/O never lands inside the timed region

    def step(batch):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        data = model.data_preprocessor(batch, False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        model(data["inputs"], data["data_samples"], mode="predict")
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return (t1 - t0) * 1000, (t2 - t1) * 1000

    with torch.no_grad():
        for b in batches[: args.warmup]:
            step(b)
        torch.cuda.reset_peak_memory_stats()
        pre, fwd = [], []
        with PowerSampler() as power:
            for b in batches[args.warmup:]:
                a, c = step(b)
                pre.append(a)
                fwd.append(c)

    pre, fwd = np.asarray(pre), np.asarray(fwd)
    tot = pre + fwd
    row = {
        "modality": modality, "frames": len(tot),
        "mean_ms": tot.mean(), "p50_ms": np.percentile(tot, 50),
        "p95_ms": np.percentile(tot, 95), "p99_ms": np.percentile(tot, 99),
        "preprocess_ms": pre.mean(), "forward_ms": fwd.mean(),
        "fps": 1000.0 / tot.mean(),
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "mean_power_w": power.mean_w,
        "gpu": torch.cuda.get_device_name(0),
        "host": platform.node(),
    }
    model = None  # release GPU memory before the next modality
    torch.cuda.empty_cache()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", nargs="+", default=["camera", "lidar", "fused"], choices=["camera", "lidar", "fused"])
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", required=True, help="machine label, e.g. hpc3 or laptop")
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
