# Fusion, Robustness, and Trust: Evaluating BEVFusion for AV Perception

**Team:** Adam Sabry · Arvind R. · Kathleen Ngo-Nguyen
**Course:** CMPE 249, Fall 2026 · Project option 1 (Apply & Evaluate). Every model is pretrained and frozen, and nothing is trained.

**Report:** [PDF](TODO-link) · **Video demo (2 min):** [YouTube](https://www.youtube.com/watch?v=Xgxh-2c1px0)

**Question:** Can a camera + LiDAR perception stack tell when it is no longer trustworthy, before it fails?

We evaluate BEVFusion (camera + LiDAR fusion for 3D detection) on nuScenes along four axes. What does fusion cost? What breaks it naturally (fog, darkness, glare, blur, a dead camera)? What breaks it on purpose (adversarial camera perturbations)? And can a runtime trust signal flag unreliable perception? See [Status](#status) for what is finished and what is still open.

## Key results

| Finding | Evidence | Details |
|---|---|---|
| **Fusion becomes a liability under attack.** A camera perturbation of 1/255 per pixel pushes the fused model below LiDAR-only, and PGD at 8/255 leaves it at 43% of LiDAR-only's mAP. | Fused mAP 0.680 clean → 0.278 (PGD, ε = 8/255), LiDAR-only 0.645 | [`attacks/README.md`](attacks/README.md) |
| **Image checks can't see attacks, but cross-modal agreement can.** | Fused-vs-LiDAR agreement flags PGD frames with AUROC 0.96, while camera health scores 0.49 (chance) | [`attacks/README.md`](attacks/README.md) §3 |
| **The rule-based monitor catches strong darkness and blur, but misses glare and mild corruptions.** | Severity 5 on 105 nuScenes-mini frames: dark 100%, blur 100%, fog 36%, glare 0% flagged, with 0 false alarms on clean frames | [Trust monitor](#trust-monitor-adam) |
| **The trust monitor runs live on real webcams.** | About 28–30 FPS on CPU, 3-minute runs without crashes, self-test and preflight | [Live demo](#live-demo-quick-start) |
| **Modality comparison under natural corruptions and day/night/rain.** | Scripts committed, not yet run. No results in the repo yet | [Modality comparison](#modality-comparison-natural-corruptions-and-daynightrain-arvind) |
| **Cost of fusion** (latency, memory, power). | Script committed, not yet run. No results in the repo yet | [Cost](#cost-latency-memory-power-arvind) |

![Fused accuracy vs. attack strength](results/attacks/map_vs_eps.png)

## What "camera", "LiDAR" and "fused" mean here

All detector numbers come from the **mmdetection3d v1.4 port of BEVFusion** (`projects/BEVFusion`), run on SJSU HPC3. The original BEVFusion is [mit-han-lab/bevfusion](https://github.com/mit-han-lab/bevfusion) ([paper](https://arxiv.org/abs/2205.13542)). We switched to the mmdetection3d port because it runs in the course environment and lets every script share one model build.

| Name | Model |
|---|---|
| `fused` | LiDAR + camera checkpoint |
| `lidar` | LiDAR-only checkpoint. Camera corruptions and attacks cannot reach it, so it is run clean once and used as a flat reference |
| `camera` | **Stand-in, not a camera-only model.** The mmdetection3d port ships no camera-only checkpoint, so this is the fused checkpoint with every LiDAR input removed (LiDAR BEV features zeroed, camera branch given empty point clouds). It scores ≈0 mAP even on clean images, so it is not a usable baseline |

## Repository layout

```
.
├── attacks/            FGSM/PGD on the camera images, cross-modal agreement, figures (Kathleen)
├── eval/               Modality / corruption / split evaluation and latency profiling on HPC3 (Arvind)
│   └── hpc_common.py   Shared helpers. Reuses the model build in attacks/run_attack_sweep.py
├── ros2_ws/src/        ROS 2 Humble packages
│   ├── fault_injector/ Corruptions (fog, dark, glare, blur, drop). corruptions.py is shared by every tool
│   ├── trust_monitor/  Per-camera health + scene trust. health.py is shared by every tool
│   └── bev_perception/ Planned live BEVFusion node (not used, see "ROS 2" below)
├── tools/              Monitor evaluation (monitor_*.py, extract_frames.py, calibrate_monitor.py)
│                       and the live demo (live_demo.py, camera_id.py, camera_probe.py, demo_e2e.py)
├── scenarios/          Scripted 90 s live-demo run (demo_full.json)
├── scripts/            One-command live demo (run_demo.bat / run_demo.ps1)
├── configs/            Corruption and monitor thresholds, monitor fixes (YAML)
├── tests/              Unit tests for the ROS-free logic (no GPU, ROS or camera needed)
├── docs/               DEMO.md, DEMO_ROS2.md, demo self-test report, ROS topic contract
└── results/            CSVs, tables and figures (per-frame dumps stay on HPC3, git-ignored)
    ├── attacks/        Attack sweeps, example image, cross-modal agreement
    ├── tables/         Monitor results (synthetic and real frames), demo self-test
    └── figures/        Monitor severity sweep, demo screenshots
```

`tools/nuscenes_to_rosbag.py` and `scripts/setup_env.sh` belong to the original plan (MIT codebase, ROS bag replay) and are not needed for any result below. Not committed (see `.gitignore`): `data/`, `checkpoints/`, `third_party/`, `rosbags/`.

## Setup on SJSU HPC3 (detector experiments)

The course provides a ready mmdetection3d environment, the full nuScenes dataset and pre-generated info files under `/data/cmpe249-fa26/`. Everything you write goes in your student folder. GPU work runs as Slurm batch jobs.

### 1. Code, data link and venv (login node)

```bash
mkdir -p /data/cmpe249-fa26/students/$USER && cd $_
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128   # GitHub/pip go through the cluster proxy

git clone -b v1.4.0 --depth 1 https://github.com/open-mmlab/mmdetection3d.git
git clone https://github.com/arvindrangarajan2024/bevfusion-robustness-trust.git

cd mmdetection3d && mkdir -p data
ln -s /data/cmpe249-fa26/datasets/nuscenes/v1.0-trainval data/nuscenes
ls data/nuscenes/nuscenes_infos_val.pkl            # pre-generated mmdet3d 1.4 info file

/data/cmpe249-fa26/envs/mmdet3d-cu118/bin/python -m venv --system-site-packages \
    /data/cmpe249-fa26/students/$USER/venv
source /data/cmpe249-fa26/students/$USER/venv/bin/activate
pip install "pandas==2.2.3" "numpy==1.26.*"        # mmdet3d imports pandas, so keep numpy pinned
pip install --no-deps lyft_dataset_sdk
```

### 2. Compile BEVFusion's `bev_pool` op (CPU node)

The op's `setup.py` does not target the P100 (`sm_60`) by default. Without it, jobs fail with *"no kernel image is available for execution on the device"*.

```bash
cd /data/cmpe249-fa26/students/$USER/mmdetection3d
sed -i "s/'-gencode=arch=compute_70,code=sm_70'/'-gencode=arch=compute_60,code=sm_60', '-gencode=arch=compute_70,code=sm_70'/" \
    projects/BEVFusion/setup.py

srun -p defq -n 1 --time=01:00:00 --pty bash        # then, on the CPU node:
source /data/cmpe249-fa26/students/$USER/venv/bin/activate
cd /data/cmpe249-fa26/students/$USER/mmdetection3d
export CUDA_HOME=/data/cmpe249-fa26/envs/cuda-11.8 PATH=/data/cmpe249-fa26/envs/cuda-11.8/bin:$PATH
export FORCE_CUDA=1 MAX_JOBS=1
python projects/BEVFusion/setup.py develop          # ~10 min, ends with "Finished processing dependencies"
exit
```

### 3. Checkpoints

From the [mmdetection3d BEVFusion model zoo](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0/projects/BEVFusion). Use them as downloaded. **No spconv weight conversion** is needed in this environment, and converting breaks the LiDAR encoder.

```bash
mkdir -p /data/cmpe249-fa26/students/$USER/ckpt && cd $_
B=https://download.openmmlab.com/mmdetection3d/v1.1.0_models/bevfusion
wget $B/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth   # fused, ~160 MB
wget $B/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933.pth       # LiDAR-only, ~45 MB
```

### 4. Job template

All GPU commands below go inside a job script like this (P100, short GPU queue):

```bash
#!/bin/bash
#SBATCH --job-name=bevfusion
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
export TORCH_HOME=/data/cmpe249-fa26/students/$USER/cache/torch
source /data/cmpe249-fa26/students/$USER/venv/bin/activate
cd /data/cmpe249-fa26/students/$USER/mmdetection3d
export PYTHONPATH=$PWD:${PYTHONPATH:-}
REPO=/data/cmpe249-fa26/students/$USER/bevfusion-robustness-trust
CKPT=/data/cmpe249-fa26/students/$USER/ckpt
OUT=/data/cmpe249-fa26/students/$USER/results

# <command from the sections below>
```

Submit with `sbatch job.sbatch`, check with `squeue -u $USER`, and read `logs/`. Each student may use two GPU nodes at a time, and extra array tasks wait in the queue.

**Smoke test** (20 frames, about 2 minutes), to check the setup before anything else:

```bash
python tools/test.py \
  projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py \
  $CKPT/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth \
  --cfg-options test_dataloader.dataset.indices=20 test_evaluator.format_only=True \
                test_evaluator.jsonfile_prefix=$OUT/smoke
```

## Running the experiments

The detector experiments all use the same 300 evenly spaced nuScenes val frames, so results compare across workstreams.

### Adversarial attacks and cross-modal agreement (Kathleen)

**Status:** done.

```bash
# GPU: attack sweep, one run per (attack, ε). PGD takes ≈45 min per run on a P100 and FGSM ≈15 min,
# so we ran each as a Slurm array task. The folder names below are what the agreement script expects.
for E in 0 1 2 4 8
do
  python $REPO/attacks/run_attack_sweep.py --modality fused --attack pgd  --eps $E \
      --max-frames 300 --ckpt-dir $CKPT --out $OUT/pgd300/fused_eps$E
  python $REPO/attacks/run_attack_sweep.py --modality fused --attack fgsm --eps $E \
      --max-frames 300 --ckpt-dir $CKPT --out $OUT/fgsm300_health/fused_eps$E
done
python $REPO/attacks/run_attack_sweep.py --modality lidar --attack pgd --eps 0 1 2 4 8 \
    --max-frames 300 --ckpt-dir $CKPT --out $OUT/pgd300/lidar_eps0-1-2-4-8

# GPU: one clean-vs-attacked example image (~5 min)
python $REPO/attacks/visualize_attack.py --ckpt-dir $CKPT --eps 8 \
    --out $REPO/results/attacks/example_attack.png

# Login node (seconds): merge the per-run CSVs, then make figures, table and agreement
for A in pgd fgsm
do
  D=$OUT/$( [ $A = pgd ] && echo pgd300 || echo fgsm300_health )
  head -1 $D/fused_eps0/${A}_sweep.csv > $REPO/results/attacks/${A}_sweep.csv
  tail -q -n +2 $D/*/${A}_sweep.csv >> $REPO/results/attacks/${A}_sweep.csv
done
cd $REPO
python attacks/plot_attack_results.py --pgd results/attacks/pgd_sweep.csv \
    --fgsm results/attacks/fgsm_sweep.csv --out results/attacks
python attacks/cross_modal_agreement.py --results $OUT --out results/attacks/agreement
```

Full method, threat model, results and per-run folder layout: [`attacks/README.md`](attacks/README.md). Outputs: [`results/attacks/`](results/attacks/).

### Modality comparison, natural corruptions and day/night/rain (Arvind)

**Status:** scripts committed on Nov 16, not yet run. No results are in the repo yet.
<!-- Arvind: if you run these, replace the status line with the results table or a link to results/modalities/. -->

```bash
# Login node: scene splits
python $REPO/eval/split_scenes.py --dataroot data/nuscenes --version v1.0-trainval \
    --out $REPO/results/splits.json

# GPU: accuracy per modality, split and corruption (also logs monitor health per frame)
python $REPO/eval/evaluate_modalities.py --modality fused camera lidar \
    --corruption none fog dark glare blur drop --severity 3 \
    --splits $REPO/results/splits.json --max-frames 300 --ckpt-dir $CKPT --out $OUT/modalities
```

The script reuses the model build from `attacks/run_attack_sweep.py`, so the setup above is all it needs. It writes `summary.csv` plus per-frame predictions and camera health to `--out`.

### Cost: latency, memory, power (Arvind)

**Status:** script committed on Nov 16, not yet run.

```bash
python $REPO/eval/profile_latency.py --modality camera lidar fused --frames 200 --warmup 20 \
    --ckpt-dir $CKPT --tag hpc3 --out $REPO/results/profiling
```

Note that `camera` runs the full fused network with LiDAR zeroed, so its latency is not that of a real camera-only model.

### Trust monitor (Adam)

**Status:** done. The rule-based monitor (`ros2_ws/src/trust_monitor/`) and three optional fixes (glare, haze and a worst-camera cap, off by default in `configs/monitor_fixes.yaml`) were evaluated on a synthetic frame and on 105 real nuScenes-mini CAM_FRONT frames with simulated corruptions at severities 1 to 5. These tools run on any machine with Python. They need no GPU, mmdetection3d or HPC3.

| Severity 5, 105 real frames | Clean | Dark | Blur | Fog | Glare |
|---|---|---|---|---|---|
| Frames flagged UNTRUSTED | 0% | 100% | 100% | 36% | 0% |

At mild severity 2, only 22% of dark frames and 78% of blur frames are flagged. The camera-health computation costs about 4 ms per frame on CPU (256×704). Thresholds are uncalibrated.

| Tool | What it produces | Results |
|---|---|---|
| `tools/extract_frames.py` | Extracts nuScenes-mini camera frames for the real-frame mode | |
| `tools/monitor_baseline.py` | Baseline health per corruption (synthetic frame, or real frames with `--frames`) | `results/tables/monitor_baseline.csv`, `monitor_real_baseline.*` |
| `tools/monitor_real_severity.py` | Severity 1–5 sweep on real frames, per-rule hit rates vs. clean trip rates | `results/tables/monitor_real_severity.*`, `results/figures/monitor_real_severity.png` |
| `tools/monitor_ablation.py` | Turns each monitor fix on or off in turn | `results/tables/monitor_ablation.*`, `monitor_real_ablation.*` |
| `tools/monitor_before_after.py` | Health and scene trust with fixes off vs. on | `results/tables/monitor_before_after.*`, `monitor_real_before_after.*` |
| `tools/monitor_cost.py` | CPU time of the health computation | `results/tables/monitor_cost.csv`, `monitor_cost_real.csv` |
| `tools/calibrate_monitor.py` | Scene-split calibration of clean-frame thresholds (not yet applied) | |

Run any tool with `--help` for its options. Presentation notes with the reproduced numbers are in [`docs/presentation_adam.md`](docs/presentation_adam.md).
<!-- Adam: add the exact commands you used for the 105-frame results here if they need specific arguments. -->

## Live demo (quick start)

Camera feed → fault injector (fog, dark, glare, blur, drop at severity 1–5) → trust monitor (per-camera health and scene trust) → overlay window and mp4 recorder. Plain Python and OpenCV on the CPU. It uses the same `corruptions.py` and `health.py` as the offline tools, on 256×704 frames. It does not run BEVFusion live.

**Prerequisites:** Windows 10/11, Python 3.9 or newer on the PATH (tested with 3.12), and one or two USB cameras. It was tested with the laptop's built-in webcam plus an EMEET SmartCam C960. Close the EMEET software, Teams, Zoom and the Camera app first, because they can hold the camera.

```
git clone <this repo> && cd bevfusion-robustness-trust
scripts\run_demo.bat --selftest       # no camera needed, prints SELFTEST PASS
scripts\run_demo.bat --preflight      # READY / NOT READY, with a fix for every failure
scripts\run_demo.bat                  # the demo (records demo_out.mp4), or run_demo.ps1 with PowerShell
```

The first run creates a virtual environment in `%LOCALAPPDATA%\bevfusion-demo-venv` and installs `requirements.txt` (about a minute). The launcher finds the laptop webcam and the EMEET by capability, not by index, and prints which is which. If one is missing, its panel becomes a labelled virtual source. Optional local camera settings go in `configs/demo_cameras.local.json` (git-ignored). Try it with no camera at all:
`%LOCALAPPDATA%\bevfusion-demo-venv\Scripts\python.exe tools\live_demo.py --synthetic 2 --scenario scenarios\demo_full.json`
(after the first launcher run has created that venv).

**Keys:** `f` fog, `d` dark, `g` glare, `b` blur, `x` drop camera, `0` clear, `1`-`5` severity (`+`/`-` step it), `TAB` choose camera 1 / camera 2 / all, `F` (capital) or `m` monitor fixes on/off, `r` record, `s` screenshot, `h` key map, `q` or `ESC` quit. Keep Caps Lock off, and quit with `q` so the mp4 is finalized.

**What the overlay means:** each camera panel shows its health (0–1) and the rules that fired, and is tagged `REAL CAMERA`, `INJECTED: <corruption> (severity n)` or `NO SIGNAL`. The banner shows scene trust = 0.6 × mean camera health + 0.4 × detection consistency, TRUSTED at 0.5 and above. There is no detector in the demo, so consistency is fixed at 1.0 and the banner flips to UNTRUSTED only when mean health falls below about 0.17. Watch the per-camera health bars, because they move first. All thresholds are **uncalibrated**, so live numbers are not results.

Keys, camera notes, the demo-day checklist and a 90-second script are in [docs/DEMO.md](docs/DEMO.md). Self-test results and screenshots are in [docs/demo_selftest_report.md](docs/demo_selftest_report.md) and `results/figures/demo/`.

## ROS 2 (optional, untested)

The fault injector and trust monitor also exist as ROS 2 Humble packages in `ros2_ws/src/`, built around the same `corruptions.py` and `health.py`. **A live ROS 2 run has not been done.** The live demo above runs the same logic as plain Python instead. Live BEVFusion inside ROS 2 (`bev_perception/`, which still targets the original mit-han-lab code) is future work, and all accuracy numbers come from HPC3. An optional route is described in [docs/DEMO_ROS2.md](docs/DEMO_ROS2.md), and the topic contract is in [docs/topics.md](docs/topics.md).

## Status

**Done and tested**
- Adversarial attacks on the camera images: PGD and FGSM sweeps on 300 val frames, accuracy-vs-ε figures, a clean-vs-attacked example, and the cross-modal agreement analysis.
- Fault injector, rule-based trust monitor and the three optional monitor fixes, evaluated on a synthetic frame and on 105 real nuScenes-mini frames (severity sweep, per-fix ablation, CPU cost).
- 172 unit tests that need no ROS, GPU or camera (`pytest tests/`).
- Live demo, tested with real cameras (laptop webcam plus EMEET on Windows): headless and windowed runs at about 28–30 FPS, 3-minute runs with no crashes, mp4 and mjpg recording read back, a no-camera mode, and a self-test and preflight.

**Not done**
- Modality comparison under natural corruptions, day/night/rain splits and latency profiling (scripts committed, not run).
- Threshold calibration on real frames (the monitor and fix thresholds are placeholders).
- Validation of the monitor against detection accuracy on natural corruptions (done for attacks, see [`attacks/README.md`](attacks/README.md) §3).
- A live run of the ROS 2 pipeline, and live BEVFusion inside the demo (future work).
- The physical demo checks: covering a lens, aiming at a bright window, and unplugging a camera (software stand-ins only).
- Two-stage runtime monitor combining 2D camera health with 3D cross-modal agreement (future work).
- Sky-region masking for the camera-health checks (future work).

## Tests

```bash
pip install -r requirements.txt
pytest tests/
```

The tests cover the corruption functions, monitor scores and fixes, the monitor tools, the live demo (with virtual cameras) and the HPC3 scripts' NumPy helpers. They need no GPU, ROS, camera or mmdetection3d.

## Limitations

- No true camera-only checkpoint in the mmdetection3d port, and the `camera` stand-in is not a substitute.
- Attacks perturb only the camera images, because LiDAR's hard voxelization blocks gradients (the fallback anticipated in the proposal).
- Detector results use a 300-frame val subset, so numbers are close to but not identical with official full-val results.
- Monitor thresholds are uncalibrated, and monitor results use simulated corruptions.
- Small run-to-run differences (≈±0.004 mAP) come from non-deterministic GPU operations in BEVFusion.

## Team contributions

| Member | Workstream | Main code and results |
|---|---|---|
| **Kathleen Ngo-Nguyen** (GitHub: NonKaffeinated) | HPC3 BEVFusion setup, adversarial attacks, cross-modal agreement | `attacks/` (all files), `results/attacks/`, HPC3 setup fixes (`sm_60` build, dependencies, checkpoints, subset evaluation) |
| **Adam Sabry** (GitHub: AdamSabry1233) | Fault injector, trust monitor and fixes, monitor evaluation, live demo | `ros2_ws/src/fault_injector/`, `ros2_ws/src/trust_monitor/`, `configs/monitor_fixes.yaml`, `tools/monitor_*.py`, `tools/live_demo.py` and camera tools, `scenarios/`, `scripts/run_demo.*`, `docs/DEMO*.md`, monitor tables and figures, most of `tests/` |
| **Arvind R.** (GitHub: arvindrangarajan2024) | Repository scaffold, modality / corruption / profiling pipeline on HPC3 | Initial project structure, `eval/` (`hpc_common.py`, `evaluate_modalities.py`, `profile_latency.py`) |

## Data and licenses

- **nuScenes** v1.0-trainval and v1.0-mini ([terms](https://www.nuscenes.org/terms-of-use)). Read in place from the course server, not redistributed.
- **Checkpoints:** mmdetection3d BEVFusion (links above). **mmdetection3d** is Apache-2.0.