# Fusion, Robustness, and Trust: Evaluating BEVFusion for AV Perception

**Team:** Adam Sabry, Arvind R., Kathleen Ngo-Nguyen
**Project option:** 1 (Apply & Evaluate). Every model is pretrained and frozen, and nothing is trained.

**Summary.** This is a CMPE 249 project on BEVFusion (camera + LiDAR fusion for 3D detection on nuScenes). It is
Option 1: every model is pretrained and frozen. Arvind reproduces BEVFusion and compares the camera-only, LiDAR-only and
fused checkpoints, Kathleen runs adversarial attacks, and Adam owns the fault injector, the rule-based trust monitor and
the live webcam demo. See [Status](#status) for what is finished, tested and still open.

We compare BEVFusion's **camera-only**, **LiDAR-only** and **fused** checkpoints on nuScenes, looking at:

1. **Fusion cost:** accuracy (mAP/NDS) against latency, GPU memory and power.
2. **Natural robustness:** fog, dark, glare, blur and dropped-camera corruptions (nuScenes-C style).
3. **Adversarial robustness:** FGSM/PGD perturbations of the camera images only.
4. **Runtime trust:** whether a rule-based monitor (brightness, sharpness, detection consistency) flags unreliable perception *before* accuracy drops.

Upstream model: [mit-han-lab/bevfusion](https://github.com/mit-han-lab/bevfusion) ([paper](https://arxiv.org/abs/2205.13542)).
Embedded/TensorRT build: [CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution).

---

## Repository layout

```
.
├── ros2_ws/src/                  ROS 2 Humble packages (ament_python)
│   ├── bev_perception/           BEVFusion inference node → Detection3DArray + RViz markers
│   ├── fault_injector/           Republishes corrupted camera topics (fog, dark, glare, blur, drop)
│   └── trust_monitor/            Per-camera health + scene trust scores
├── attacks/                      Offline FGSM/PGD against the camera branch (PyTorch)
├── eval/                         Modality comparison, day/night + rain splits, latency profiling
├── tools/                        nuScenes → ROS 2 bag conversion; live demo (live_demo.py, camera_id.py, ...)
├── configs/                      Corruption and monitor thresholds (YAML)
├── scenarios/                    Scripted 90 s live-demo run (demo_full.json)
├── scripts/                      Environment setup; one-command live demo (run_demo.bat / run_demo.ps1)
├── tests/                        Unit tests for ROS-free logic (run on any machine)
├── docs/                         ROS interface contract, notes
└── results/                      Plots and tables only (raw dumps are git-ignored)
```

Not committed (see `.gitignore`): `data/` (nuScenes), `checkpoints/`, `third_party/` (upstream BEVFusion), `rosbags/`.

## Who owns what

| Workstream | Owner | Main code |
|---|---|---|
| BEVFusion reproduction, ROS 2 node, modality comparison | Arvind | `ros2_ws/src/bev_perception`, `tools/`, `eval/evaluate_modalities.py` |
| Fault injector, trust monitor, live webcam demo | Adam | `ros2_ws/src/fault_injector`, `ros2_ws/src/trust_monitor` |
| Adversarial attacks across modalities | Kathleen | `attacks/` |
| Latency/resource profiling, integration | Everyone | `eval/profile_latency.py` |

## Running the experiments on HPC3 (main route)

All accuracy, robustness and profiling numbers come from **mmdetection3d v1.4's BEVFusion port on SJSU HPC3**.
Every script reuses the same model build (`attacks/run_attack_sweep.py` → `eval/hpc_common.py`).

```bash
cd /data/cmpe249-fa26/students/$USER/mmdetection3d      # mmdet3d v1.4.0 checkout with data/nuscenes
export PYTHONPATH=$PWD:$PYTHONPATH
REPO=/path/to/bevfusion-robustness-trust
CKPT=/data/cmpe249-fa26/students/$USER/ckpt
OUT=/data/cmpe249-fa26/students/$USER/results

# 1. Day/night + clear/rain scene splits
python $REPO/eval/split_scenes.py --dataroot data/nuscenes --version v1.0-trainval --out $REPO/results/splits.json

# 2. Modality comparison under natural corruptions (also logs trust-monitor health per frame)
python $REPO/eval/evaluate_modalities.py --modality fused camera lidar \
    --corruption none fog dark glare blur drop --severity 3 \
    --splits $REPO/results/splits.json --max-frames 300 --ckpt-dir $CKPT --out $OUT/modalities

# 3. Adversarial sweep (Kathleen)
python $REPO/attacks/run_attack_sweep.py --modality fused camera lidar --attack pgd --eps 0 1 2 4 8 \
    --ckpt-dir $CKPT --max-frames 300 --out $OUT/attacks

# 4. Latency / memory / power
python $REPO/eval/profile_latency.py --modality camera lidar fused --frames 200 --warmup 20 \
    --ckpt-dir $CKPT --tag hpc3 --out $OUT/profiling

# 5. Figures
python $REPO/eval/plot_results.py --attacks $OUT/attacks/pgd_sweep.csv \
    --modalities $OUT/modalities/summary.csv --profiling $OUT/profiling/*.csv --out $REPO/results/figures
```

Commit the CSVs and figures to `results/`. The per-frame `.pkl` dumps stay on HPC3 (git-ignored).

**Modality caveat for the report:** mmdet3d has no camera-only BEVFusion checkpoint, so "camera" means the
fused checkpoint with every LiDAR input zeroed. Image corruptions and attacks cannot reach "lidar", so it is
run clean once and shown as a flat reference.

## Live demo (quick start)

Camera feed -> fault injector (fog, dark, glare, blur, drop at severity 1-5) -> trust monitor (per-camera health and
scene trust) -> overlay window and mp4 recorder. Plain Python and OpenCV on the CPU; it uses the same `corruptions.py`
and `health.py` as the offline tools, on 256x704 frames. It does not run BEVFusion live.

**Prerequisites:** Windows 10/11, Python 3.9 or newer on the PATH (tested with 3.12), and one or two USB cameras. It
was tested with the laptop's built-in webcam plus an EMEET SmartCam C960. Close the EMEET software, Teams, Zoom and the
Camera app first, because they can hold the camera.

```
git clone <this repo> && cd bevfusion-robustness-trust
scripts\run_demo.bat --selftest       # no camera needed; prints SELFTEST PASS
scripts\run_demo.bat --preflight      # READY / NOT READY, with a fix for every failure
scripts\run_demo.bat                  # the demo (records demo_out.mp4); or run_demo.ps1 with PowerShell
```

The first run creates a virtual environment in `%LOCALAPPDATA%\bevfusion-demo-venv` and installs `requirements.txt`
(about a minute). The launcher finds the laptop webcam and the EMEET by capability, not by index, and prints which is
which; if one is missing its panel becomes a labelled virtual source. Optional local camera settings go in
`configs/demo_cameras.local.json` (git-ignored). Try it with no camera at all:
`%LOCALAPPDATA%\bevfusion-demo-venv\Scripts\python.exe tools\live_demo.py --synthetic 2 --scenario scenarios\demo_full.json`
(after the first launcher run has created that venv).

**Keys:** `f` fog, `d` dark, `g` glare, `b` blur, `x` drop camera, `0` clear, `1`-`5` severity (`+`/`-` step it),
`TAB` choose camera 1 / camera 2 / all, `F` (capital) or `m` monitor fixes on/off, `r` record, `s` screenshot,
`h` key map, `q` or `ESC` quit. Keep Caps Lock off, and quit with `q` so the mp4 is finalized.

**What the overlay means:** each camera panel shows its health (0-1) and the rules that fired, and is tagged
`REAL CAMERA`, `INJECTED: <corruption> (severity n)` or `NO SIGNAL`. The banner shows scene trust
= 0.6 x mean camera health + 0.4 x detection consistency, TRUSTED at 0.5 and above. There is no detector in the demo,
so consistency is fixed at 1.0 and the banner flips to UNTRUSTED only when mean health falls below about 0.17; watch
the per-camera health bars, they move first. All thresholds are **uncalibrated**, so live numbers are not results.

Keys, camera notes, the demo-day checklist and a 90-second script are in [docs/DEMO.md](docs/DEMO.md). An optional,
untested ROS 2 route is in [docs/DEMO_ROS2.md](docs/DEMO_ROS2.md).

## Status

**Done and tested**
- Fault injector, rule-based trust monitor and the three optional monitor fixes (glare, haze, worst-camera cap; off by default).
- 172 unit tests that need no ROS, GPU or camera (`pytest tests/`).
- Live demo, tested with real cameras (laptop webcam plus EMEET on Windows): headless and windowed runs at about 28-30 FPS,
  3-minute runs with no crashes, mp4 and mjpg recording read back, a no-camera mode, and a self-test and preflight.
  Details and numbers: [docs/DEMO.md](docs/DEMO.md) and [docs/demo_selftest_report.md](docs/demo_selftest_report.md).

**Not done**
- Threshold calibration on real frames (the monitor and fix thresholds are placeholders).
- Validation of the monitor against detection accuracy on the full set.
- A live run of the ROS 2 pipeline, and live BEVFusion inside the demo (future work).
- The physical demo checks: covering a lens, aiming at a bright window, and unplugging a camera (software stand-ins only).

## ROS 2 live pipeline (optional, for the demo)

The ROS 2 packages below are for the live demo only. They have not been run yet, and
`bev_perception/model_wrapper.py` still targets the original mit-han-lab code (TODO).

Requirements: Ubuntu 22.04, ROS 2 Humble, a CUDA GPU, Python 3.10.

```bash
# 1. Fetch upstream BEVFusion at a pinned commit and install its Python deps
bash scripts/setup_env.sh

# 2. Put nuScenes under data/nuscenes (start with v1.0-mini), then build the BEVFusion info files:
#    see third_party/bevfusion/README.md "Data Preparation"

# 3. Download the pretrained checkpoints into checkpoints/
bash third_party/bevfusion/tools/download_pretrained.sh   # then move the .pth files to checkpoints/

# 4. Build the ROS 2 workspace
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
```

### Running the ROS 2 pipeline

```bash
# Convert nuScenes-mini to a ROS 2 bag
python tools/nuscenes_to_rosbag.py --dataroot data/nuscenes --version v1.0-mini --out rosbags/mini

# Full pipeline: BEVFusion node + fault injector + trust monitor + RViz
ros2 launch bev_perception pipeline.launch.py modality:=fused corruption:=fog severity:=3
ros2 bag play rosbags/mini
```

ROS topics and message types are listed in [docs/topics.md](docs/topics.md).

## Tests

```bash
pip install -r requirements.txt
pytest tests/
```

These cover the corruption functions, monitor scores and the HPC3 scripts' NumPy helpers.
They don't need ROS, mmdet3d or a GPU.

## Timeline

| Week | Dates | Milestone |
|---|---|---|
| 1 | Oct 1–7 | Proposal; ROS 2 Humble + CUDA env; nuScenes-mini |
| 2 | Oct 8–14 | Reproduce mAP/NDS on mini; fault-injector design; attack env |
| 3 | Oct 15–21 | nuScenes → ROS 2 bag; fault-injector node; first FGSM/PGD on camera-only |
| 4 | Oct 22–28 | BEVFusion ROS 2 node + RViz; monitor v1; attack sweep across modalities |
| 5 | Oct 29–Nov 4 | Modality accuracy comparison; monitor validation + webcam demo; accuracy vs. ε plots |
| 6 | Nov 5–11 | Integration; day/night + rain splits |
| 7 | Nov 12–18 | Full evaluation; latency/resource profiling (laptop vs. HPC) |
| 8 | Nov 19–25 | Report, demo video, presentation |
| — | **Nov 26** | **Final submission** |

**Fallback:** if LiDAR-branch gradients turn out to be non-differentiable for attacks, the attack workstream narrows to camera-only comparisons.
