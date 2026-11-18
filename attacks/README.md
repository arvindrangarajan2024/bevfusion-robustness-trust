# attacks/ — Adversarial robustness of the camera branch

**Owner:** Kathleen

**Question:** How much do small, invisible perturbations of the six camera images degrade BEVFusion, and how much of that loss does LiDAR fusion recover?

Only the camera inputs are attacked. LiDAR goes through hard voxelization, which is not differentiable, so gradients cannot reach the raw points. That makes the LiDAR-only model a natural reference: camera attacks cannot touch it.

## Headline result

On 300 nuScenes val frames, a perturbation of **1/255 per pixel** is enough to push the fused model **below LiDAR-only** (mAP 0.504 vs. 0.645). At 8/255, PGD leaves the fused model at **43%** of LiDAR-only's mAP. In this setup, adding the camera branch turns into a liability under attack: LiDAR does not rescue the fused model.

![mAP and NDS vs. attack strength](../results/attacks/map_vs_eps.png)

## Results (300 val frames, evenly spaced)

| Model | Attack | ε (/255) | mAP | NDS | mAP vs. LiDAR-only |
|---|---|---|---|---|---|
| Fused | none | 0 | 0.680 | 0.709 | 105% |
| Fused | PGD | 1 | 0.504 | 0.617 | 78% |
| Fused | PGD | 2 | 0.390 | 0.558 | 61% |
| Fused | PGD | 4 | 0.316 | 0.511 | 49% |
| Fused | PGD | 8 | 0.278 | 0.492 | 43% |
| Fused | FGSM | 1 | 0.571 | 0.652 | 88% |
| Fused | FGSM | 2 | 0.543 | 0.638 | 84% |
| Fused | FGSM | 4 | 0.551 | 0.644 | 85% |
| Fused | FGSM | 8 | 0.579 | 0.658 | 90% |
| LiDAR-only | none | — | 0.645 | 0.697 | 100% |
| Fused, LiDAR removed | none | 0 | 0.003 | 0.044 | 1% |

Full table: [`results/attacks/table.md`](../results/attacks/table.md). Raw numbers: `results/attacks/pgd_sweep.csv`, `results/attacks/fgsm_sweep.csv`.

**Observations**

- **Clean baseline reproduces BEVFusion.** Fused 0.680 mAP / 0.709 NDS matches the published mmdetection3d result for this checkpoint (≈0.68 / 0.71).
- **PGD degrades the fused model steadily as ε grows.** Every ε ≥ 1 puts it below LiDAR-only.
- **FGSM is weaker and plateaus,** with a slight recovery at larger ε. A single large step along the clean-image gradient overshoots once the model's response stops being locally linear. PGD re-computes the gradient at every step, so it keeps finding damage. This is why iterative attacks are the standard robustness measure.
- **Image health does not see the attack.** On spot checks, the trust monitor's brightness/sharpness score stays at 1.00 on attacked frames while mAP drops. The FGSM per-frame dumps include these scores for the monitor analysis.
- **The camera-reliant stand-in collapses.** The fused checkpoint with every LiDAR input removed detects almost nothing even on clean images, so it cannot serve as a camera-only baseline. It is excluded from the figure. As a robustness note: total LiDAR loss makes this model fail outright rather than degrade gracefully.

## Threat model

- Untargeted, white-box, L∞ budget in pixel space (0–255), applied to all 6 cameras at once.
- ε ∈ {0, 1, 2, 4, 8} / 255. The perturbation is applied before mean/std normalization, so ε means the same as in image space. Logs confirm the achieved L∞ equals ε.
- **FGSM:** one step of size ε.
- **PGD:** 10 steps, step size 2.5·ε/10 (= ε/4), random start, projection onto the ε-ball after every step. Seed fixed at 0.
- **Loss: score suppression ("vanishing" attack).** Gradient ascent on minus the sum of the detection head's pre-NMS class scores above 0.1, from the TransFusion head's last decoder layer (`sigmoid(heatmap) × query_heatmap_score`). No ground truth is used. The goal is to make objects disappear.
- Model in `eval()` mode, weights frozen; only the images change.

## Models compared

| Name in code | What it is |
|---|---|
| `fused` | BEVFusion LiDAR+camera checkpoint (mmdet3d `...-5239b1af.pth`), camera images attacked |
| `lidar` | BEVFusion LiDAR-only checkpoint (`...-2628f933.pth`); run clean once, shown as a flat reference |
| `camera` | Fused checkpoint with the LiDAR BEV features zeroed and the camera branch given empty point clouds (no LiDAR depth hint). mmdet3d has no camera-only checkpoint; see the observation above |

## Files

```
attacks/
├── README.md                this file
├── fgsm_pgd.py              FGSM / PGD core and the score-suppression loss
├── run_attack_sweep.py      Builds the models, attacks a frame subset, scores with nuScenes,
│                            dumps per-frame predictions (+ camera health)
└── plot_attack_results.py   Sweep CSVs → map_vs_eps.png/.pdf and table.md
```

`run_attack_sweep.py` is also imported by `eval/hpc_common.py` (`build`, `to_pixels`, `from_pixels`, `subset_gt`, `_pick`). Keep those names and signatures stable.

## Running (SJSU HPC3)

Uses the shared course environment (mmdetection3d 1.4 `projects/BEVFusion`), not the ROS 2 setup. Run from inside an mmdetection3d v1.4.0 checkout with `data/nuscenes` symlinked:

```bash
source /data/cmpe249-fa26/students/$USER/venv/bin/activate
cd /data/cmpe249-fa26/students/$USER/mmdetection3d
export PYTHONPATH=$PWD:$PYTHONPATH
python /path/to/repo/attacks/run_attack_sweep.py \
    --modality fused --attack pgd --eps 0 1 2 4 8 --max-frames 300 \
    --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt \
    --out /data/cmpe249-fa26/students/$USER/results/attacks
```

For speed, the sweeps were run as Slurm job arrays, one task per (model, ε), on P100s (about 8 s per frame for PGD, about 45 min per 300-frame task). Each task wrote its own folder; the CSVs were then merged and plotted:

```bash
python attacks/plot_attack_results.py --pgd results/attacks/pgd_sweep.csv \
    --fgsm results/attacks/fgsm_sweep.csv --out results/attacks
```

Setup notes for HPC3: compile `bev_pool` with `sm_60` added to `projects/BEVFusion/setup.py` (the P100 is not in its default list); install `pandas` and `lyft_dataset_sdk` into the venv; use the original checkpoints, since no spconv conversion is needed in this environment.

## Outputs

Each run writes `<attack>_sweep.csv` (modality, attack, eps, mAP, NDS, n_frames) and one pickle per (model, ε) in `frames/`. Each record holds:

`sample_token, model, attack, eps, boxes_3d, scores, labels, camera_health, camera_flags, linf_norm, runtime_s`

`camera_health` uses the same function as the corruption runs (`eval/hpc_common.camera_health_scores`). It is present in the FGSM runs; the PGD sweep ran before it was added.

Per-frame dumps live on HPC3 (git-ignored): `/data/cmpe249-fa26/students/014224769/results/{pgd300,fgsm300_health}/*/frames/`.

## Limitations

- Camera-only attack; LiDAR points are not perturbed.
- 300-frame val subset (the same frames as the corruption experiments), so mAP is close to but not identical with official full-val numbers.
- White-box attack with full gradient access; a real attacker would need a physical or transfer attack.
- No true camera-only checkpoint; the LiDAR-removed stand-in is not a substitute.
- Small run-to-run differences (about ±0.004 mAP) come from non-deterministic GPU operations in BEVFusion.
