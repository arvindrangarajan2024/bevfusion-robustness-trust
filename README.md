# Fusion, Robustness, and Trust: Evaluating BEVFusion for AV Perception

**Team:** Adam Sabry, Arvind R., Kathleen Ngo-Nguyen
**Project option:** 1 (Apply & Evaluate). Every model is pretrained and frozen, and nothing is trained.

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
├── tools/                        nuScenes → ROS 2 bag conversion
├── configs/                      Corruption and monitor thresholds (YAML)
├── scripts/                      Environment setup (fetches pinned upstream BEVFusion)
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

## Setup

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

## Running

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

These cover the corruption functions and monitor scores. They don't need ROS or a GPU.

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
