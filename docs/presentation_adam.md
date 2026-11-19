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
- Result on a **synthetic test frame** (gradient + checkerboard, severity-5 corruptions), per-camera health:
  CLEAN 1.00, DARK 0.17, BLUR 0.04 (reproduced value 0.0417; the old slide said 0.05), FOG 0.86, GLARE 1.00.
- 3-camera setup (FRONT_LEFT, FRONT, FRONT_RIGHT), 1 camera dead: mean camera health 0.67 (2 of 3 fine).
  Label this "mean camera health", not "scene trust": scene trust for the same case is 0.80 (consistency 1.0).
- Reproduce: `python tools/monitor_baseline.py` -> `results/tables/monitor_baseline.csv`.
- Status: scoring code and unit tests done (44 pass). ROS 2 nodes written but **not yet run live**.
  Webcam demo script not yet written.
- Caveat on the slide: synthetic frame, not nuScenes.

### Slide 9: Negative results and planned fixes
- Glare is missed (health 1.00). The rule only looks at mean brightness, and a small bright disc
  barely moves the mean.
- Fog is weak (0.86 at severity 5). The starting contrast threshold is a guess.
- A dead camera is hidden by averaging: 1 of 3 dead still gives a mean of 0.67.
- PGD attacks are invisible to image-quality rules: the images still look healthy.
  (Kathleen's runs: fused mAP falls 0.680 -> 0.278 at eps=8 while the images stay clean-looking.)
- Fixes: bright-region (saturated-fraction) rule; scene trust capped by the worst camera;
  fog contrast threshold calibrated from percentiles of clean nuScenes-mini frames.
  Implementation status is updated in section (d) below. The calibration on real data is **pending**.

### Progress row (Adam)
- Done: rule-based monitor, corruption library, 44 unit tests, 3 baseline runs on a synthetic frame.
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
Clean scores 1.00. Darkness drops to 0.17 and blur to 0.04, so those two are caught. Fog only drops to 0.86.
Glare scores 1.00, so it is missed completely. And with three cameras, one dead gives a mean camera health of 0.67,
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
   scores 1.00. The planned fix is a saturated-fraction rule.
5. **Does it catch PGD?** No. PGD perturbs pixels imperceptibly, so image statistics stay clean. Kathleen's
   fused-vs-LiDAR agreement is the proposed complement; ask her for its detection numbers.
6. **Monitor overhead?** I have not measured it on the full pipeline. The checks are simple per-frame
   OpenCV statistics, so I expect it to be small, but that is a guess until profiled. Don't quote a number.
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

| condition (sev 5) | camera health before -> after | scene trust before -> after | flagged UNTRUSTED before -> after |
|---|---|---|---|
| clean | 1.00 -> 1.00 | 1.00 -> 1.00 | no -> no |
| dark | 0.17 -> 0.02 | 0.50 -> 0.32 | no -> yes |
| blur | 0.04 -> 0.04 | 0.43 -> 0.34 | yes -> yes |
| fog | 0.86 -> 0.33 | 0.92 -> 0.60 | no -> **no** |
| glare | 1.00 -> 0.00 | 1.00 -> 0.30 | no -> yes |
| 1 of 3 cams dead | 0.00 (mean 0.67) | 0.80 -> 0.30 | no -> yes |

How to read this honestly:
- The glare rule, worst-camera cap and haze rule all change the score in the intended direction on this frame.
- **These thresholds are NOT calibrated on real data.** They are placeholders, and the haze one was set with this
  synthetic frame in view (its clean contrast is 46), so this is a check that the mechanism works, not evidence of
  performance. No nuScenes frames were available, and the calibration tool (`tools/calibrate_monitor.py`, split by
  scene, tested on synthetic scenes only) has **not been run on real frames**.
- Fog is still not flagged UNTRUSTED (0.60 > 0.5) even though its camera health fell from 0.86 to 0.33.
- The haze rule also fires on the dark frame (low contrast), so dark is penalised twice. Not a problem for detection, but it means the
  rules overlap; the drop-one-rule ablation (pending) would show it.
- The worst-camera cap makes any single dead camera mark the scene untrusted. Whether that is too strict is unknown without real data.
- Still **pending**: nuScenes-mini calibration, drop-one-rule / mean-vs-worst / severity 1-5 ablations (Step C),
  and health vs per-frame accuracy (Step D, needs HPC pickles). Until D exists, claim "detects corruption", never "predicts accuracy drop".
