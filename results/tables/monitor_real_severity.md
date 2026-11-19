nuScenes-mini CAM_FRONT, 105 frames, uncalibrated thresholds, no threshold changes. Percent of frames flagged; 3 identical cameras, consistency 1.0.

Scene level = scene trust < 0.5 (UNTRUSTED). Camera level = at least one camera-level rule fired.

### scene level, fixes off

| corruption | sev1 | sev2 | sev3 | sev4 | sev5 |
|---|---|---|---|---|---|
| dark | 4.8 | 21.9 | 72.4 | 98.1 | 100.0 |
| blur | 0.0 | 78.1 | 100.0 | 100.0 | 100.0 |
| fog | 0.0 | 0.0 | 0.0 | 1.0 | 36.2 |
| glare | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| CLEAN (false alarm) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### scene level, fixes on

| corruption | sev1 | sev2 | sev3 | sev4 | sev5 |
|---|---|---|---|---|---|
| dark | 8.6 | 45.7 | 91.4 | 100.0 | 100.0 |
| blur | 1.9 | 98.1 | 100.0 | 100.0 | 100.0 |
| fog | 0.0 | 0.0 | 1.9 | 48.6 | 88.6 |
| glare | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| CLEAN (false alarm) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### camera level, fixes off

| corruption | sev1 | sev2 | sev3 | sev4 | sev5 |
|---|---|---|---|---|---|
| dark | 71.4 | 100.0 | 100.0 | 100.0 | 100.0 |
| blur | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| fog | 39.0 | 68.6 | 86.7 | 99.0 | 100.0 |
| glare | 26.7 | 23.8 | 20.0 | 22.9 | 27.6 |
| CLEAN (false alarm) | 26.7 | 26.7 | 26.7 | 26.7 | 26.7 |

### camera level, fixes on

| corruption | sev1 | sev2 | sev3 | sev4 | sev5 |
|---|---|---|---|---|---|
| dark | 74.3 | 100.0 | 100.0 | 100.0 | 100.0 |
| blur | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| fog | 64.8 | 94.3 | 99.0 | 100.0 | 100.0 |
| glare | 60.0 | 65.7 | 76.2 | 76.2 | 84.8 |
| CLEAN (false alarm) | 61.0 | 61.0 | 61.0 | 61.0 | 61.0 |

### Per-rule hit rate vs clean-frame trip rate (fixes on; % of frames)

Each pair is (clean trip rate, hit rate) for one rule on one corruption: the x and y of a ROC-style point. A rule is useful for a corruption when hit is high and clean trip is low. Severity 5 shown; all severities are in `monitor_real_severity_rules.csv`.

| rule | corruption | clean_trip_pct | hit_pct |
|---|---|---|---|
| too_dark | dark | 6.7 | 74.3 |
| too_dark | blur | 6.7 | 6.7 |
| too_dark | fog | 6.7 | 0.0 |
| too_dark | glare | 6.7 | 0.0 |
| blurry | dark | 20.0 | 74.3 |
| blurry | blur | 20.0 | 100.0 |
| blurry | fog | 20.0 | 100.0 |
| blurry | glare | 20.0 | 27.6 |
| low_contrast | dark | 0.0 | 74.3 |
| low_contrast | fog | 0.0 | 74.3 |
| dead_camera | dark | 0.0 | 25.7 |
| glare | dark | 21.9 | 0.0 |
| glare | blur | 21.9 | 21.0 |
| glare | fog | 21.9 | 0.0 |
| glare | glare | 21.9 | 84.8 |
| haze | dark | 21.0 | 74.3 |
| haze | blur | 21.0 | 27.6 |
| haze | fog | 21.0 | 100.0 |
| haze | glare | 21.0 | 0.0 |

Clean-frame trip rate per rule: too_dark 6.7%, overexposed 0.0%, blurry 20.0%, low_contrast 0.0%, dead_camera 0.0%, glare 21.9%, haze 21.0%.
