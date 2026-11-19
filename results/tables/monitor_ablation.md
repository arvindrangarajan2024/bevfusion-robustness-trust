| condition | config | camera_health | mean_camera_health | scene_trust | untrusted | camera_flags |
|---|---|---|---|---|---|---|
| dark | all_off | 0.1742 | 0.1742 | 0.5045 | no | too_dark|low_contrast |
| dark | glare_alone | 0.1742 | 0.1742 | 0.5045 | no | too_dark|low_contrast |
| dark | cap_alone | 0.1742 | 0.1742 | 0.4742 | yes | too_dark|low_contrast |
| dark | haze_alone | 0.0170 | 0.0170 | 0.4102 | yes | too_dark|low_contrast|haze |
| dark | all_on | 0.0170 | 0.0170 | 0.3170 | yes | too_dark|low_contrast|haze |
| blur | all_off | 0.0417 | 0.0417 | 0.4250 | yes | blurry |
| blur | glare_alone | 0.0417 | 0.0417 | 0.4250 | yes | blurry |
| blur | cap_alone | 0.0417 | 0.0417 | 0.3417 | yes | blurry |
| blur | haze_alone | 0.0417 | 0.0417 | 0.4250 | yes | blurry |
| blur | all_on | 0.0417 | 0.0417 | 0.3417 | yes | blurry |
| fog | all_off | 0.8588 | 0.8588 | 0.9153 | no | low_contrast |
| fog | glare_alone | 0.8588 | 0.8588 | 0.9153 | no | low_contrast |
| fog | cap_alone | 0.8588 | 0.8588 | 0.9153 | no | low_contrast |
| fog | haze_alone | 0.3284 | 0.3284 | 0.5970 | no | low_contrast|haze |
| fog | all_on | 0.3284 | 0.3284 | 0.5970 | no | low_contrast|haze |
| glare | all_off | 1.0000 | 1.0000 | 1.0000 | no |  |
| glare | glare_alone | 0.0000 | 0.0000 | 0.4000 | yes | glare |
| glare | cap_alone | 1.0000 | 1.0000 | 1.0000 | no |  |
| glare | haze_alone | 1.0000 | 1.0000 | 1.0000 | no |  |
| glare | all_on | 0.0000 | 0.0000 | 0.3000 | yes | glare |
| 1_cam_dead | all_off | 0.0000 | 0.6667 | 0.8000 | no | dead_camera |
| 1_cam_dead | glare_alone | 0.0000 | 0.6667 | 0.8000 | no | dead_camera |
| 1_cam_dead | cap_alone | 0.0000 | 0.6667 | 0.3000 | yes | dead_camera |
| 1_cam_dead | haze_alone | 0.0000 | 0.6667 | 0.8000 | no | dead_camera |
| 1_cam_dead | all_on | 0.0000 | 0.6667 | 0.3000 | yes | dead_camera |

camera_health is the health of camera 1 (the dead camera in 1_cam_dead); mean_camera_health is the mean over
the 3 cameras; scene_trust = 0.6 x mean camera health + 0.4 x consistency (1.0), then the cap if enabled.
Synthetic frame, severity 5, thresholds uncalibrated placeholders from `configs/monitor_fixes.yaml`.

Independence of the flags:
- The three flags are implemented independently in `health.py` (no flag reads another). The glare and haze rules
  change camera health; the worst-camera cap acts only on scene trust and never changes camera health.
- The effects are not independent in what they act on: the cap is applied to the camera scores the other two rules
  produce, so with glare or haze on, the cap sees the lowered scores.
- The haze rule also fires on the dark frame, not only on fog (dark: haze_alone vs all_off). It does not change
  blur, glare or the dead camera. `camera_flags` shows which rules fired.
