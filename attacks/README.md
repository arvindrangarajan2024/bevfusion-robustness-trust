# attacks/ — Adversarial robustness of the camera branch

**Owner:** Kathleen

**Questions:**
1. How much do small, invisible perturbations of the six camera images degrade BEVFusion, and how much of that loss does LiDAR fusion recover?
2. Can the system tell, at runtime, that it is being attacked?

Only the camera inputs are attacked. LiDAR goes through hard voxelization, which is not differentiable, so gradients cannot reach the raw points. That makes the LiDAR-only model a natural reference: camera attacks cannot touch it.

## Headline results

- **Fusion becomes a liability under attack.** On 300 nuScenes val frames, a perturbation of **1/255 per pixel** pushes the fused model **below LiDAR-only** (mAP 0.504 vs. 0.645). At 8/255, PGD leaves the fused model at **43%** of LiDAR-only's mAP. LiDAR does not rescue the fused model.
- **Image checks can't see the attack; cross-modal agreement can.** The trust monitor's camera health does not change (0.92 → 0.93) and separates attacked from clean frames no better than chance (AUROC 0.49). Agreement between the fused and LiDAR-only detections flags PGD frames with **AUROC 0.96**.

![mAP and NDS vs. attack strength](../results/attacks/map_vs_eps.png)

## 1. Accuracy under attack (300 val frames, evenly spaced)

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
- **Cameras help a little when clean and hurt a lot when attacked.** Clean fusion gains 3.5 mAP points over LiDAR-only; PGD at 8/255 costs 37.
- **PGD degrades the fused model steadily as ε grows.** Every ε ≥ 1 puts it below LiDAR-only.
- **FGSM is weaker and plateaus,** with a slight recovery at larger ε. A single large step along the clean-image gradient overshoots once the model's response stops being locally linear. PGD re-computes the gradient at every step, so it keeps finding damage. This is why iterative attacks are the standard robustness measure.
- **The camera-reliant stand-in collapses.** The fused checkpoint with every LiDAR input removed detects almost nothing even on clean images, so it cannot serve as a camera-only baseline. It is excluded from the figure. As a robustness note: total LiDAR loss makes this model fail outright rather than degrade gracefully.

## 2. Qualitative example

One val frame (index 1510), PGD at 8/255. The two camera views look identical; the amplified difference shows faint, structured noise. Across all six cameras, confident detections drop from **34 to 4**, while the monitor's camera health stays at 1.00 for this frame.

![Clean vs. attacked example](../results/attacks/example_attack.png)

The frame was chosen as the busiest of 20 candidates from the evaluation set, so it is a clear illustration rather than a typical case; Section 1 gives the averages over 300 frames.

## 3. Detecting the attack at runtime: cross-modal agreement

Following the instructor's suggestion, we tested whether **agreement between the fused and LiDAR-only detections** can act as a runtime trust signal. Camera attacks cannot reach the LiDAR-only model, so if the fused model is being fooled, the two should stop seeing the same objects.

Per frame, fused and LiDAR-only detections (score > 0.3) are matched one-to-one: same class, BEV centres within 2 m (the nuScenes matching rule), greedy by score. **Agreement** is the F1 overlap of the two sets (1 = identical); **retained** is the share of LiDAR-only detections the fused model still finds. No ground truth is used, so the signal is available at runtime.

| Condition | Agreement | LiDAR objects retained | Fused dets / frame | Camera health |
|---|---|---|---|---|
| Clean | 0.90 | 94% | 16.9 | 0.92 |
| PGD ε = 1 | 0.50 | 37% | 6.0 | — |
| PGD ε = 2 | 0.34 | 24% | 3.7 | 0.93 |
| PGD ε = 4 | 0.27 | 19% | 3.0 | — |
| PGD ε = 8 | 0.28 | 19% | 3.1 | 0.93 |
| FGSM ε = 2 | 0.75 | 66% | 11.1 | 0.93 |
| FGSM ε = 8 | 0.82 | 75% | 12.2 | 0.93 |

LiDAR-only finds 15.7 objects per frame on average. Health is "—" where that PGD run predates health logging.

**How well each signal separates attacked from clean frames (AUROC; 1.0 = perfect, 0.5 = chance):**

| Attack | ε | Cross-modal agreement | Camera health |
|---|---|---|---|
| PGD | 1 | 0.93 | — |
| PGD | 2 | **0.96** | 0.49 |
| PGD | 4 | 0.97 | — |
| PGD | 8 | **0.97** | 0.48 |
| FGSM | 1 | 0.76 | 0.49 |
| FGSM | 2 | 0.82 | 0.48 |
| FGSM | 4 | 0.80 | 0.48 |
| FGSM | 8 | 0.69 | 0.46 |

![Agreement vs. attack strength](../results/attacks/agreement/agreement_vs_eps.png)

**Observations**

- **Agreement collapses under PGD and flags attacked frames almost perfectly,** even at 1/255 (AUROC 0.93).
- **Camera health is blind to the attack.** The perturbation is too small to change brightness, contrast or sharpness, so attacked frames score the same as clean ones (AUROC ≈ 0.5). Average health is 0.92 rather than 1.00 because some real frames (dark or rainy) already fail a check.
- **FGSM is caught less reliably** (0.69–0.82) because it does less damage, mirroring its plateau in Section 1.
- **Detection counts fall faster than mAP.** At PGD ε = 1 the fused model keeps only 6 detections above 0.3 but still scores 0.50 mAP, because mAP ranks detections at every confidence level, while the attack mainly pushes scores below the 0.3 cut.

Files: [`results/attacks/agreement/`](../results/attacks/agreement/) (`agreement_table.md`, `agreement.csv`, `auroc.csv`, and `frames.csv` with every frame's values for the monitor-validity analysis).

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
| `lidar` | BEVFusion LiDAR-only checkpoint (`...-2628f933.pth`); run clean once, shown as a flat reference and used as the agreement reference |
| `camera` | Fused checkpoint with the LiDAR BEV features zeroed and the camera branch given empty point clouds (no LiDAR depth hint). mmdet3d has no camera-only checkpoint; see Section 1 |

## Files

```
attacks/
├── README.md                  this file
├── fgsm_pgd.py                FGSM / PGD core and the score-suppression loss
├── run_attack_sweep.py        Builds the models, attacks a frame subset, scores with nuScenes,
│                              dumps per-frame predictions (+ camera health)
├── plot_attack_results.py     Sweep CSVs → map_vs_eps.png/.pdf, slide figures, table.md
├── visualize_attack.py        One frame clean vs. attacked: camera views + top-down detections (GPU)
└── cross_modal_agreement.py   Fused-vs-LiDAR agreement and AUROC vs. camera health (CPU only)
```

`run_attack_sweep.py` is also imported by `eval/hpc_common.py` (`build`, `to_pixels`, `from_pixels`, `subset_gt`, `_pick`). Keep those names and signatures stable.

## Running (SJSU HPC3)

Uses the shared course environment (mmdetection3d 1.4 `projects/BEVFusion`), not the ROS 2 setup. GPU steps run from inside an mmdetection3d v1.4.0 checkout with `data/nuscenes` symlinked:

```bash
source /data/cmpe249-fa26/students/$USER/venv/bin/activate
cd /data/cmpe249-fa26/students/$USER/mmdetection3d
export PYTHONPATH=$PWD:$PYTHONPATH

# 1. Sweep (GPU)
python /path/to/repo/attacks/run_attack_sweep.py \
    --modality fused --attack pgd --eps 0 1 2 4 8 --max-frames 300 \
    --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt \
    --out /data/cmpe249-fa26/students/$USER/results/attacks

# 2. Example image (GPU, ~5 min)
python /path/to/repo/attacks/visualize_attack.py \
    --ckpt-dir /data/cmpe249-fa26/students/$USER/ckpt --eps 8 \
    --out /path/to/repo/results/attacks/example_attack.png
```

For speed, the sweeps were run as Slurm job arrays, one task per (model, ε), on P100s (about 8 s per frame for PGD, about 45 min per 300-frame task). Each task wrote its own folder; the CSVs were then merged. The remaining steps run on the login node in seconds:

```bash
# 3. Figures and table
python attacks/plot_attack_results.py --pgd results/attacks/pgd_sweep.csv \
    --fgsm results/attacks/fgsm_sweep.csv --out results/attacks

# 4. Cross-modal agreement
python attacks/cross_modal_agreement.py \
    --results /data/cmpe249-fa26/students/$USER/results --out results/attacks/agreement
```

Setup notes for HPC3: compile `bev_pool` with `sm_60` added to `projects/BEVFusion/setup.py` (the P100 is not in its default list); install `pandas` and `lyft_dataset_sdk` into the venv; use the original checkpoints, since no spconv conversion is needed in this environment.

## Outputs

Each sweep run writes `<attack>_sweep.csv` (modality, attack, eps, mAP, NDS, n_frames) and one pickle per (model, ε) in `frames/`. Each record holds:

`sample_token, model, attack, eps, boxes_3d, scores, labels, camera_health, camera_flags, linf_norm, runtime_s`

`camera_health` uses the same function as the corruption runs (`eval/hpc_common.camera_health_scores`). It is present in the FGSM runs and in the PGD reruns at ε = 2 and 8; the original PGD sweep ran before it was added.

Per-frame dumps live on HPC3 (git-ignored) under `/data/cmpe249-fa26/students/<student-id>/results/`:
`pgd300/` (PGD sweep, all models), `pgd300_health/` (PGD ε = 2, 8 with health), `fgsm300_health/` (FGSM with health).

## Limitations

- Camera-only attack; LiDAR points are not perturbed.
- 300-frame val subset (the same frames as the corruption experiments), so mAP is close to but not identical with official full-val numbers.
- White-box digital attack with full gradient access; a real attacker would need a physical or transfer attack.
- No true camera-only checkpoint; the LiDAR-removed stand-in is not a substitute.
- **Agreement detection, tested offline:** AUROC compares each frame's clean and attacked versions; a deployed monitor would need a fixed threshold and would have to run the LiDAR-only model alongside the fused one (extra compute). An attacker who knows about the monitor could try to keep the fused detections close to LiDAR's while still causing harm; this adaptive case was not tested.
- Agreement and AUROC are computed with a 0.3 score threshold and 2 m matching distance; other settings will shift the numbers.
- Small run-to-run differences (about ±0.004 mAP) come from non-deterministic GPU operations in BEVFusion.