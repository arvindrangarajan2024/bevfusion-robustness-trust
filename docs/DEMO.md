# Live demo

Camera source (webcam / USB camera / video / images) -> **fault injector** (corrupts the feed live) ->
**trust monitor** (per-camera health + scene trust) -> **overlay window + mp4 recorder**.

Plain Python + OpenCV, CPU only, Windows-friendly. It is `tools/live_demo.py`. It calls the same
`corruptions.apply` and `health.camera_health` / `health.scene_trust` as the offline tools (nothing is copied), on
frames resized to the model-input size **256x704**. Live BEVFusion is not part of this demo (future work), so the
detection-consistency term is fixed at 1.0 and scene trust is `0.6 x mean(camera health) + 0.4`.

## Launch (one command)

```
scripts\run_demo.bat
```
or
```
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
```
Both run `python tools/live_demo.py --cams 0 1 --record demo_out.mp4`. The first run creates a virtual environment in
`%LOCALAPPDATA%\bevfusion-demo-venv` (outside OneDrive, so its ~20k files are not synced; override with the
`DEMO_VENV` environment variable) and installs `requirements.txt`. Extra arguments are passed through, for example
`scripts\run_demo.bat --size 640x480 --log demo_log.csv`.

Other sources: `--cams 0` (webcam only), `--video a.mp4 --video b.mp4`, `--images some_folder`. Run
`python tools/live_demo.py --help` for every option.

## Keys

| key | action |
|---|---|
| `f` `d` `g` `b` | fog, dark, glare, blur |
| `x` | drop (dead camera) |
| `0` | clear (no corruption) |
| `+` / `-` | severity 1-5 |
| `TAB` | which camera gets the corruption: cam 0, cam 1, ..., ALL |
| `F` (capital) or `m` | monitor fixes on/off (glare rule, haze rule, worst-camera cap) |
| `r` | start/stop recording |
| `s` | screenshot to `demo_shots/` |
| `h` | show/hide the key map |
| `q` or `ESC` | quit (closing the window also quits) |

Caps Lock changes the letters: `F` turns the fixes on/off, `f` is fog. Keep Caps Lock off.

## What is on screen

- Banner: **scene trust** and TRUSTED / UNTRUSTED (UNTRUSTED when scene trust < 0.5).
- One panel per camera: **camera health** (0-1), the **rules that fired** by name, and `REAL CAMERA` or
  `INJECTED: <corruption> severity N`. A camera that cannot be read shows `NO SIGNAL` and is scored as a dead
  camera (the `dead_camera` rule fires).
- Footer: FPS, monitor time per frame in ms, fixes ON/OFF, the processing size 256x704, and the tag
  **UNCALIBRATED THRESHOLDS**.

The two numbers are different quantities. Camera health is per camera. Scene trust combines the mean camera health
with detection consistency; with one dead camera of two it is still above 0.5 (mean health 0.5 gives trust 0.70),
which is exactly the weakness the worst-camera cap addresses.

## Camera notes (laptop webcam + EMEET SmartCam C960)

- Default request is 1280x720 with MJPG. If the camera refuses it, the demo falls back to 640x480. Use
  `--size WxH` to choose another size (for example `--size 1920x1080`, usually slower).
- OpenCV cannot list camera names, only indices. `python tools/live_demo.py --list-cams` probes indices 0-5 and prints
  the index and the resolution that opened. Unplug and replug the EMEET and compare the two listings to learn
  its index. The laptop webcam is normally 0 and the USB camera 1, but the order can change.
- **Close the EMEET's own software** (EMEET Studio / Link, auto-framing, AI tracking) before the demo, or set
  exposure to manual there. The software can hold the camera so OpenCV cannot open it, and auto-exposure changes
  how dark and glare look: a dark scene is brightened back up, and a bright window is toned down, so your result
  will not match the numbers in these notes.
- On Windows the demo uses the DirectShow backend (DSHOW) and falls back to MSMF if DSHOW cannot open the index.
- If a camera is unplugged mid-run the panel switches to NO SIGNAL (the monitor sees a dead camera) and the demo
  keeps trying to reopen it every 2 seconds.

## Pre-demo checklist

1. `python tools/live_demo.py --selftest` (no cameras needed). It must print `SELFTEST PASS`.
2. `python tools/live_demo.py --list-cams`. Both cameras must show `OPEN`.
3. Close the EMEET software and any app that uses the camera (Teams, Zoom, the Windows Camera app).
4. Camera test: `scripts\run_demo.bat`, check both panels show video, press `d` and watch camera health fall, `0` to clear.
5. Record test: press `r`, wait 5 s, press `r` again. The console prints `saved ...: OK, N frames`. Open the file in a player.
6. Fresh-terminal run: close the terminal, open a new one, run the launch command once more exactly as you will on stage.
7. Set the room lighting: a normal lit room, one bright window or lamp reachable for the glare step.

## Troubleshooting

| symptom | fix |
|---|---|
| A panel shows NO SIGNAL | wrong index (`--list-cams`), camera used by another app, or the EMEET software is holding it. Close those and restart. |
| `index N: not available` for the USB camera | try another USB port (a USB 3 port for 1080p), unplug and replug, close the EMEET software. |
| Window will not open, "no GUI" message | `opencv-python-headless` shadowed `opencv-python`. Run `pip uninstall -y opencv-python-headless opencv-python`, then `pip install opencv-python==4.11.0.86` in the demo venv. |
| Slow start or very slow with a camera | MSMF can take several seconds to open. DSHOW is tried first; if you see lag set `--size 640x480`. |
| Picture too dark / too bright and the corruption looks wrong | auto-exposure. Set manual exposure or use fixed room light. |
| The mp4 will not play | the file is only finalized when the demo exits normally (`q`, window close, Ctrl+C). If the demo was killed, use `--codec mjpg` (writes `.avi`, readable even if cut off). Re-encode with VLC or ffmpeg if a player rejects mp4v. |
| Window is bigger than the screen | `--scale 1.0` (default is 1.25). |
| Keys do nothing | click the demo window so it has focus; check Caps Lock. |

## 90-second demo script

1. (0-10 s) Both cameras live, `REAL CAMERA`, scene trust high, TRUSTED. Say: "Camera health per camera, scene trust for the whole system."
2. (10-35 s) Press `d`, then `+` to rise from severity 3 to 5: camera health falls, `too_dark` fires. Press `0`. Press `b` and `+`: `blurry` fires. Press `0`. Press `f` and `+`: fog lowers contrast; point out which rule fired (rules are by name on screen).
3. (35-50 s) Cover one lens with your hand (a real dead camera), or press `x`. `dead_camera` fires, camera health goes to 0. Say: "Scene trust only drops to about 0.7 and stays TRUSTED: mean health hides one dead camera." Uncover / press `0`.
4. (50-65 s) Aim a camera at a bright window or lamp, or press `g`. Be honest: glare is mostly missed with the default rules (health stays high). Say: "This is a known gap; the glare rule exists but is off by default and uncalibrated." (With `F` on, the placeholder glare rule does fire on the synthetic `g` patch, but on real nuScenes frames it did not reach UNTRUSTED; see `docs/presentation_adam.md`.)
5. (65-80 s) Press `TAB` to select cam 1 only, press `x`, then `F` to turn the fixes on: the worst-camera cap pulls scene trust down to worst camera + 0.3 (0.30 here), so it flips to UNTRUSTED. Press `F` again to show the difference.
6. (80-90 s) Press `0`, end on the per-camera health values, press `r` to stop the recording.

## Results reproduced by the demo are not new evidence

The monitor thresholds are uncalibrated placeholders. The offline results on real nuScenes frames are in
`docs/presentation_adam.md` and `results/tables/`. Live behaviour depends on the room, the camera and its
auto-exposure, so do not quote live numbers as a result.

## Verified in development vs needs a camera check

See the report at the end of the work, or `git log`. In short: logic, rendering, recording, and the file/synthetic
sources are tested without a camera. The laptop webcam opened at 1280x720 via DSHOW and produced frames in a headless
run. The EMEET, the interactive window and keys, and live recording from a camera still need a check by hand.
