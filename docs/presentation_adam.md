# Adam's presentation material (Thu Nov 19, 10 min + 5 min Q&A)

Status as of Nov 18. Everything below is limited to what exists today.
"Pending" means it has not been run.

## Authorship note
The commits authored as `Your Name <your.email@example.com>` are mine:
`7788380` (project scaffold, including `fault_injector`, `trust_monitor`, `health.py`, `corruptions.py`)
and `1f118b0` (HPC3 modality comparison and profiling). `.mailmap` maps that placeholder email to
Adam Sabry, so `git shortlog -sne` shows them under my name. GitHub's contributor graph ignores `.mailmap`
and will keep showing them as an unlinked author. History was not rewritten.

## (a) Replacement slide text

### Slide 8: Live trust monitor (rule-based, no learning)
- Fixed-rule monitor: per-camera health from brightness, sharpness, contrast and dead-frame checks,
  combined with detection-count stability into a scene trust score. Nothing is trained.
- Result on a **synthetic test frame** (gradient + checkerboard, severity-5 corruptions), **camera health**
  (0-1, per camera): CLEAN 1.00, DARK 0.17, BLUR 0.04 (reproduced value 0.0417; the old slide said 0.05),
  FOG 0.86, GLARE 1.00. Label the column "camera health", not "scene trust".
- 3-camera setup (FRONT_LEFT, FRONT, FRONT_RIGHT), 1 camera dead: **mean camera health** 0.67 (2 of 3 fine);
  **scene trust** for the same case is 0.80 (consistency 1.0), which is still above the 0.5 UNTRUSTED line.
- Scene trust (with consistency 1.0) for the other cases: DARK 0.50 (not flagged UNTRUSTED), BLUR 0.43 (flagged),
  FOG 0.92, GLARE 1.00. Dark is caught at the camera level (flags `too_dark`, `low_contrast`, camera health 0.17)
  but is NOT flagged UNTRUSTED at the scene level (0.5045 vs the 0.5 line).
- Reproduce: `python tools/monitor_baseline.py` -> `results/tables/monitor_baseline.csv`.
- Status: scoring code and unit tests done (52 pass). ROS 2 nodes written but **not yet run live**.
  Webcam demo script not yet written.
- Caveat on the slide: synthetic frame, not nuScenes.

### Slide 9: Negative results and planned fixes
- Glare is missed (camera health 1.00). The rule only looks at mean brightness, and a small bright disc
  barely moves the mean.
- Fog is weak (camera health 0.86 at severity 5; scene trust 0.92). The starting contrast threshold is a guess.
- A dead camera is hidden by averaging: 1 of 3 dead still gives a mean camera health of 0.67 and a scene trust of 0.80 (trusted).
- PGD attacks are invisible to image-quality rules: the images still look healthy.
  (Kathleen's runs: fused mAP falls 0.680 -> 0.278 at eps=8 while the images stay clean-looking.)
- Fixes: bright-region (saturated-fraction) rule; scene trust capped by the worst camera;
  fog contrast threshold calibrated from percentiles of clean nuScenes-mini frames.
  Implementation status is in section (e) below. The calibration on real data is **pending**.

### Progress row (Adam)
- Done: rule-based monitor, corruption library, 52 unit tests, baseline run on a synthetic frame.
- In progress: glare / worst-camera / fog fixes (config flags).
- Pending: calibration on nuScenes-mini, ablations (drop-one-rule, mean vs worst, severity sweep),
  monitor validity (health vs per-frame accuracy, needs HPC pickles), live ROS 2 + webcam demo.

## (b) ~3-minute speaker script
"My part is the trust monitor: a way for the system to say how much it should believe its own perception.
I deliberately made it rule-based. With a frozen pretrained model and no training, a handful of
interpretable checks is auditable and costs almost nothing to run.

For each camera it measures brightness, sharpness, and contrast, and checks for an all-black frame.
Each rule scales a 0-to-1 health score down. Scene trust combines the camera scores with how stable the
detection count is over the last few frames.

Here are the baseline numbers. I want to be clear that they come from a synthetic test frame, not nuScenes.
These are camera health scores. Clean is 1.00. Darkness drops camera health to 0.17 and blur to 0.04, so both
are flagged at the camera level. At the scene level, blur is flagged untrusted (scene trust 0.43), but dark sits at 0.50,
just above the line, so it is not. Fog only drops camera health to 0.86. Glare scores 1.00, so it is missed completely. And with three cameras, one dead gives a mean camera health of 0.67,
and the scene trust is still 0.80, so the scene counts as trusted. That is averaging hiding a total failure.

Those are the negative results, and they point at the fixes: a bright-region rule for glare, a cap on trust
from the worst camera, and thresholds for fog calibrated from clean nuScenes data. PGD attacks are a different
problem. The images look fine, so image-quality rules can't see them. That is why Kathleen's cross-modal
agreement is the complementary signal.

What is not done yet: the ROS nodes have not been run live, the webcam demo isn't written, and I haven't
calibrated on real data or checked whether low health actually lines up with accuracy drops. That needs the
HPC per-frame logs, and it is my plan for the next week."

## (c) Likely Q&A
1. **Why rule-based, no learning?** Option 1 freezes everything pretrained and forbids training. Rules are
   interpretable and near-free. The cost is that they miss what they have no rule for (glare, PGD).
2. **Why a synthetic clip?** nuScenes-mini frames were not available on my machine when I ran the baseline.
   It gives a controlled, reproducible check that each rule responds, and it says nothing about real-world accuracy.
3. **Was it tested on nuScenes?** Not yet by me. The monitor code is called inside the HPC evaluation
   scripts and logs camera health per frame, but I have not analysed those logs. Pending.
4. **Why was glare missed?** Mean brightness barely moves when a small region saturates; severity-5 glare
   gets camera health 1.00. The planned fix is a saturated-fraction rule.
5. **Does it catch PGD?** No. PGD perturbs pixels imperceptibly, so image statistics stay clean. Kathleen's
   fused-vs-LiDAR agreement is the proposed complement; ask her for its detection numbers.
6. **Monitor overhead?** See section (g): the camera-health computation takes about 3.6 ms (256x704) to 7.0 ms (450x800)
   per frame on one CPU core of a laptop-class CPU, fixes off; not measured on the full pipeline or on GPU.
7. **What does "before it fails" mean here?** The monitor flags degraded inputs. Whether trust falls *before*
   accuracy falls is not shown yet (needs per-frame accuracy joined on frame token). Until then the honest
   claim is "detects corruption", not "predicts accuracy drop".
8. **What is left by Nov 26?** Calibrate thresholds on clean nuScenes-mini; run the three ablations;
   health-vs-accuracy analysis from HPC pickles; run the ROS 2 pipeline and webcam demo; final figures.

## (d) Deck claims my part cannot support yet
- "Monitor validity: health vs per-frame accuracy (data logged)": the logging code exists, but no analysis
  or data is in the repo. Say "logging implemented, analysis pending".
- The three promised ablations (drop-one-rule, mean vs worst, severity 1-5 sweep): not run.
- "Live monitor in ROS 2": nodes are written but have not been run live.
- Anything implying the six slide-8 numbers come from nuScenes, or from a real clip.
- "Calibrated thresholds": still the original guesses.
- Any monitor overhead figure.

## (e) Results of the slide-9 fixes (synthetic frame only)
Reproduce: `python tools/monitor_before_after.py`; config `configs/monitor_fixes.yaml`; tests `tests/test_monitor_fixes.py`
(52 tests pass in total). All fixes are behind config flags, OFF by default, so the baseline numbers did not change.

All numbers are severity 5 on the conftest frame, 3 cameras with identical frames (except the dead-camera row),
detection consistency 1.0. "Camera health" is 0-1 per camera; "mean" is over the 3 cameras. "Scene trust" =
0.6 x mean camera health + 0.4 x consistency, plus the worst-camera cap in the "after" column.

| condition | camera health, cam 1 (before -> after) | mean camera health, 3 cams (before -> after) | scene trust (before -> after) | UNTRUSTED (before -> after) |
|---|---|---|---|---|
| clean | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 | no -> no |
| dark | 0.17 -> 0.02 | 0.17 -> 0.02 | 0.50 -> 0.32 | no -> yes |
| blur | 0.04 -> 0.04 | 0.04 -> 0.04 | 0.43 -> 0.34 | yes -> yes |
| fog | 0.86 -> 0.33 | 0.86 -> 0.33 | 0.92 -> 0.60 | no -> **no** |
| glare | 1.00 -> 0.00 | 1.00 -> 0.00 | 1.00 -> 0.30 | no -> yes |
| 1 of 3 cams dead | 0.00 -> 0.00 (the dead cam) | 0.67 -> 0.67 | 0.80 -> 0.30 | no -> yes |

Full-precision values: `results/tables/monitor_before_after.csv`.

How to read this honestly:
- The glare rule, worst-camera cap and haze rule all change the score in the intended direction on this frame.
- **These thresholds are NOT calibrated on real data.** They are placeholders, and the haze one was set with this
  synthetic frame in view (its clean contrast is 46), so this is a check that the mechanism works, not evidence of
  performance. No nuScenes frames were available, and the calibration tool (`tools/calibrate_monitor.py`, split by
  scene, tested on synthetic scenes only) has **not been run on real frames**.
- Fog is still not flagged UNTRUSTED (0.60 > 0.5) even though its camera health fell from 0.86 to 0.33 (scene trust 0.92 -> 0.60).
- The haze rule also fires on the dark frame (low contrast), so dark is penalised twice. Not a problem for detection, but it means the
  rules overlap; the drop-one-rule ablation (pending) would show it.
- The worst-camera cap makes any single dead camera mark the scene untrusted. Whether that is too strict is unknown without real data.
- Still **pending**: nuScenes-mini calibration, drop-one-rule / mean-vs-worst / severity 1-5 ablations (Step C),
  and health vs per-frame accuracy (Step D, needs HPC pickles). Until D exists, claim "detects corruption", never "predicts accuracy drop".

## (f) What the ROS demo screenshot's "SCENE TRUST 0.17" was
I have not seen the screenshot, so this is deduced from the numbers; please confirm against it.
- **0.17 is camera health, not scene trust.** Dark camera health is 0.1742. Scene trust for dark is 0.50
  with consistency 1.0 (or 0.10 if consistency were 0: 0.6 x 0.1742). 0.17 would need a consistency of about 0.16,
  and the same screenshot shows CLEAN 1.00, which needs consistency 1.0, so a single odd consistency value
  does not explain it. The other values on the slide (FOG 0.86, GLARE 1.00) also match camera health exactly.
- **Detections / consistency were not included in that number.** The label should read "CAMERA HEALTH".
  In the ROS node these are separate topics: `/monitor/camera_health` (per camera) and `/monitor/scene_trust`
  (includes detection consistency, which defaults to 1.0 until detections arrive). The nodes have not been run live,
  so the screenshot cannot have come from a full ROS run with detections; treat it as a synthetic-frame readout.
- Relabel the slide column "camera health". If you want to show scene trust, the values are in section (a).

## (g) Ablation and cost (synthetic frame, severity 5, 3 cameras, consistency 1.0; thresholds uncalibrated)
Sources: `results/tables/monitor_ablation.{csv,md}` (`python tools/monitor_ablation.py`),
`results/tables/monitor_cost.csv` (`python tools/monitor_cost.py`). Tests: `tests/test_monitor_ablation.py` (59 tests pass in total).

**Negative-result slide, one sentence:** On the synthetic frame, the glare rule alone fixes glare (camera health 1.00 -> 0.00,
scene trust 1.00 -> 0.40, now UNTRUSTED), the worst-camera cap alone fixes the dead camera (scene trust 0.80 -> 0.30, now
UNTRUSTED) and no single fix flags fog as UNTRUSTED (haze alone lowers fog camera health 0.86 -> 0.33 but scene trust stays 0.60);
side effects: the haze rule also lowers dark camera health (0.17 -> 0.02) and the cap alone also flips dark to UNTRUSTED (0.50 -> 0.47).
(Synthetic frame, uncalibrated thresholds.)

**Live-monitor slide, one sentence:** The camera-health computation costs a median 3.6 ms per frame at 256x704 and 7.0 ms at 450x800
on one CPU (AMD Ryzen 5 220, Python 3.12.10, numpy 2.5.5, 200 runs after 20 warmup), and 3.8 ms / 8.1 ms with all fixes on;
CPU only, per camera frame, not measured in the full pipeline.
(p95: 5.4 / 11.3 ms off, 4.9 / 12.7 ms on. The p95 at 256x704 is lower with fixes on than off, which is timing noise from one
machine, so read the on/off difference as roughly 0.3-1 ms, not as exact.)

**Q: What does the monitor cost?** Median 3.6 ms per camera frame at 256x704 and 7.0 ms at 450x800 on a single CPU
(8.1 ms and 3.8 ms with the three fixes on). That is the camera-health step only, on CPU. I have not measured GPU, the ROS node, or six cameras together.

**Q: Which fix matters most?** It depends on the failure, and this is from a synthetic frame with uncalibrated thresholds, so treat it as indicative only.
Each fix is the only one that fixes its own case: glare only by the glare rule, a dead camera only by the cap. Counting conditions flipped from
trusted to UNTRUSTED (five tested): the cap alone flips 2 (dark, dead camera), haze alone flips 1 (dark), glare alone flips 1 (glare), and none flips fog.
The cap is the cheapest and broadest, but it only changes scene trust, not camera health; whether it is too strict is unknown without real data.

**Flag independence:** the flags do not read each other. The cap acts only on scene trust, and sees whatever camera scores glare/haze produce.
The haze rule also fires on the dark frame, so it is not specific to fog.
