# Adam's presentation material (Thu Nov 19, 10 min + 5 min Q&A)

Status as of Nov 19. Sections (a)-(g) use the synthetic conftest frame and are a mechanism check only; section (h) has the real
nuScenes-mini CAM_FRONT results, which differ from the synthetic ones in important ways.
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
3. **Was it tested on nuScenes?** Yes, on nuScenes-mini CAM_FRONT (105 frames from 10 scenes, uncalibrated thresholds):
   see section (h). The corruptions are simulated on real frames, not real bad weather, and I have not yet joined health to per-frame accuracy.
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
(3.8 ms and 8.1 ms with the three fixes on). That is the camera-health step only, on CPU. I have not measured GPU, the ROS node, or six cameras together.

**Q: Which fix matters most?** It depends on the failure, and this is from a synthetic frame with uncalibrated thresholds, so treat it as indicative only.
Each fix is the only one that fixes its own case: glare only by the glare rule, a dead camera only by the cap. Counting conditions flipped from
trusted to UNTRUSTED (five tested): the cap alone flips 2 (dark, dead camera), haze alone flips 1 (dark), glare alone flips 1 (glare), and none flips fog.
The cap flips the most conditions, but it only changes scene trust, not camera health; whether it is too strict is unknown without real data.

**Flag independence:** the flags do not read each other. The cap acts only on scene trust, and sees whatever camera scores glare/haze produce.
The haze rule also fires on the dark frame, so it is not specific to fog.

## (h) Real frames: nuScenes-mini CAM_FRONT, 105 frames, uncalibrated
Reproduce: `python tools/extract_frames.py` then `python tools/monitor_{baseline,before_after,ablation,cost}.py --frames data/frames`
(data and images are gitignored, never committed). Tables: `results/tables/monitor_real_{baseline,before_after,ablation}.{csv,md}`,
`monitor_cost_real.csv`, per-frame rows in `monitor_real_frames.csv`. 6 new tests need no dataset; 65 tests pass in total.

**Data.** 10 scenes, 404 CAM_FRONT keyframes; every 4th per scene = 105 frames. Tags from the scene description: day 74 frames
(7 scenes), night 21 (2 scenes), rain 10 (1 scene, "Night, after rain": a wet road at night, not necessarily falling rain).
Rain is one scene and night is two, so the splits are small and frames within a scene are not independent.
Severity-5 dark/blur/fog/glare from `corruptions.py` applied at full 1600x900. Each frame is 3 identical cameras, consistency 1.0.
"All off" = baseline; "all on" = glare + haze + worst-camera cap from `configs/monitor_fixes.yaml`. No threshold was changed or calibrated.

**False alarms on CLEAN real frames (the key check).** Clean frames flagged UNTRUSTED: **0 of 105** with fixes off and with all on
(day 0/74, night 0/21, rain 0/10; same for each fix alone). The lowest clean scene trust is 0.82 off and 0.71 on.
But the fixes cost clean-frame camera health: mean 0.962 off -> 0.880 all on (night clean: 0.961 -> 0.833 with the haze rule).
Individual rules fire on clean frames too: with fixes off, `blurry` fires on 21/105 clean frames and `too_dark` on 7/105; all on adds glare on 23 and haze on 22,
so 64/105 clean frames trip at least one camera-level rule (28/105 off) without any being flagged UNTRUSTED.

**Baseline (all fixes off), mean +/- std over frames; camera health / scene trust / % UNTRUSTED:**

| corruption (sev 5) | camera health | scene trust | UNTRUSTED |
|---|---|---|---|
| clean | 0.962 +/- 0.071 | 0.977 +/- 0.043 | 0.0% |
| dark | 0.006 +/- 0.009 | 0.404 +/- 0.005 | 100% |
| blur | 0.032 +/- 0.006 | 0.419 +/- 0.003 | 100% |
| fog | 0.264 +/- 0.151 | 0.559 +/- 0.090 | 36.2% (day 51.4, night 0, rain 0) |
| glare | 0.959 +/- 0.084 | 0.975 +/- 0.050 | 0.0% |

**All fixes on:**

| corruption | camera health | scene trust | UNTRUSTED |
|---|---|---|---|
| clean | 0.880 +/- 0.134 | 0.928 +/- 0.081 | 0.0% |
| dark | 0.001 +/- 0.003 | 0.301 +/- 0.003 | 100% |
| blur | 0.029 +/- 0.007 | 0.329 +/- 0.007 | 100% |
| fog | 0.107 +/- 0.061 | 0.406 +/- 0.060 | 88.6% (day 98.6, night 76.2, rain 40.0) |
| glare | 0.579 +/- 0.253 | 0.747 +/- 0.152 | 0.0% (day: health 0.444; night 0.993; rain 0.705) |

**Per-fix alone, % UNTRUSTED (all 105 frames):** fog: off 36.2, glare rule 36.2, cap 51.4, haze 82.9, all on 88.6.
Glare: 0.0 in every config. Dark and blur: 100 in every config.

**Where real frames differ from the synthetic frame (honest list):**
- **Dark:** on real frames it is already caught without any fix (camera health 0.006, 100% UNTRUSTED). On the synthetic frame it was borderline (health 0.17, scene trust 0.50, not flagged).
- **Fog:** on real frames the baseline already reduces health a lot (0.26) and flags 36% (51% of day frames), while the synthetic frame gave 0.86 and no flag.
  So "fog is weak" holds for night and rain frames (0% flagged at baseline) but not for day frames. The haze rule raises the day-frame detection to 98.6%, but also lowers clean night health.
- **Glare:** the glare rule lowers camera health on real frames (0.96 -> 0.58, day 0.94 -> 0.44) but **no glare frame is flagged UNTRUSTED** in any config
  (on the synthetic frame the fix did flag it). At night it barely changes anything (0.993); a likely reason is that the additive glare disc saturates fewer pixels on dark images,
  which I have not verified. Glare detection on real frames is therefore only partial.
- **Worst-camera cap:** with 3 identical cameras it is just a ceiling of (health + 0.3), so this test does not exercise the "dead camera hidden by averaging" case. That case was not run on real frames.
- **Rain:** one scene only (10 frames); treat as an example, not a rate.
- These are simulated corruptions on clean real frames, not real fog, glare or rain, and nothing is calibrated.

**Cost on CPU** (AMD Ryzen 5 220, Python 3.12.10, numpy 1.26.4, OpenCV 4.11.0, 200 runs after 20 warmup, one quiet run; camera-health step only):

| image size | fixes off median / p95 | all on median / p95 |
|---|---|---|
| 1600x900 (real full-res) | 30.5 / 39.2 ms | 37.7 / 45.6 ms |
| 256x704 | 3.4 / 5.0 ms | 4.0 / 5.6 ms |

(Section (g) timings were measured earlier with numpy 2.5.5 / OpenCV 5.1.0 on the synthetic frame; this environment has numpy 1.26.4, so don't mix the two sets.)

**Slide lines.**
- Live-monitor slide: "On nuScenes-mini CAM_FRONT (105 frames, uncalibrated), 0/105 clean frames were flagged UNTRUSTED, including 21 night and 10 after-rain frames; severity-5 dark and blur were flagged 100%, fog 36% (88.6% with the haze rule) and glare 0%."
- Negative-result slide: "Glare is still not flagged as UNTRUSTED on real frames: the glare rule cuts camera health (0.96 -> 0.58) but scene trust stays at 0.75, above the 0.5 line; at night it barely fires."
- Cost: "Camera-health cost on CPU: 30.5 ms per 1600x900 frame, 3.4 ms at 256x704 (fixes off); 37.7 / 4.0 ms with fixes on."
- Still pending: calibration, health vs per-frame accuracy (HPC pickles), live ROS 2 run, webcam demo.

## (i) Severity sweep on real frames: nuScenes-mini CAM_FRONT, 105 frames, uncalibrated
Reproduce: `python tools/monitor_real_severity.py --frames data/frames`. Outputs: `results/tables/monitor_real_severity.{csv,md}`,
`monitor_real_severity_rules.csv`, `results/figures/monitor_real_severity.png`. 69 tests pass. No threshold changed.
Definitions: **scene level** = scene trust < 0.5 (UNTRUSTED); **camera level** = at least one camera-level rule fired (any flag).
3 identical cameras, consistency 1.0, simulated corruptions on real frames.

**% of frames flagged at the scene level (fixes off -> all on), severity 1 / 2 / 3 / 4 / 5:**

| corruption | fixes off | fixes on |
|---|---|---|
| dark | 4.8 / 21.9 / 72.4 / 98.1 / 100 | 8.6 / 45.7 / 91.4 / 100 / 100 |
| blur | 0 / 78.1 / 100 / 100 / 100 | 1.9 / 98.1 / 100 / 100 / 100 |
| fog | 0 / 0 / 0 / 1.0 / 36.2 | 0 / 0 / 1.9 / 48.6 / 88.6 |
| glare | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| CLEAN (false alarm) | 0 | 0 |

**Camera level (any rule fired):** clean frames trip a rule 26.7% of the time with fixes off and 61.0% with fixes on.
Fixes off: dark 71.4 -> 100 by severity 2, blur 100 at every severity, fog 39.0 -> 100, glare 26.7 / 23.8 / 20.0 / 22.9 / 27.6 (no better than the 26.7 clean rate).
Fixes on: glare 60.0 / 65.7 / 76.2 / 76.2 / 84.8 against a 61.0 clean rate, so glare at severity 1 is indistinguishable from clean (60.0 vs 61.0).

**Per-rule hit rate vs clean-frame trip rate (severity 5, fixes on; hit % / clean trip %):**
- `glare` rule on glare: 84.8 / 21.9. It also fires on blur frames (21.0), the same as on clean frames, so it only separates glare from clean. Useful for glare, but it trips on about 1 in 5 clean frames.
- `haze` on fog: 100 / 21.0. It also fires on dark (74.3) and blur (27.6).
- `blurry` on blur: 100 / 20.0. It also fires on fog (100), dark (74.3) and glare (27.6): it is a general "image degraded" signal, not specific to blur.
- `too_dark` on dark: 74.3 / 6.7. `low_contrast` on dark and fog: 74.3 / 0.0. `dead_camera` fires on 25.7% of severity-5 dark frames (near-black).
- Clean-frame trip rates per rule: too_dark 6.7%, overexposed 0%, blurry 20.0%, low_contrast 0%, dead_camera 0%, glare 21.9%, haze 21.0%.

**Reading it honestly:**
- At the scene level there are no false alarms on clean frames, with or without the fixes. But the camera-level rules trip on 27% (off) to 61% (on) of clean frames, so a camera-level warning on its own is a weak alarm with these uncalibrated thresholds.
- Glare is never flagged at the scene level at any severity, with or without the fix; the glare rule raises the camera-level rate but starts from a high clean trip rate.
- Fog is only flagged at the scene level at severities 4 and 5; the haze rule moves detection earlier (48.6% vs 1.0% at severity 4) at the cost of more clean-frame camera-level trips.
- Dark and blur are flagged at the scene level by severity 3 even with fixes off.
- Hit rates are over 105 frames from 10 scenes, not independent samples; no confidence intervals were computed.
