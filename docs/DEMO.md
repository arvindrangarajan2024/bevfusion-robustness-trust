# Live demo

Camera source (laptop webcam + EMEET / video / images / synthetic) -> **fault injector** (corrupts the feed live) ->
**trust monitor** (per-camera health + scene trust) -> **overlay window + mp4 recorder**.

Plain Python + OpenCV, CPU only, Windows-friendly. It is `tools/live_demo.py`. It calls the same
`corruptions.apply` and `health.camera_health` / `health.scene_trust` as the offline tools (nothing is copied), on
frames resized to the model-input size **256x704**. Live BEVFusion is not part of this demo (future work), so the
detection-consistency term is fixed at 1.0 and scene trust is `0.6 x mean(camera health) + 0.4`. The banner therefore
flips to UNTRUSTED only when mean camera health is below about 0.17; **watch the per-camera health bars**, they move first.

## Launch (one command)

```
scripts\run_demo.bat
```
or
```
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
```
Both run `python tools/live_demo.py --auto-cams --record demo_out.mp4`. `--auto-cams` finds the laptop webcam and the
EMEET itself (see below), prints which index is which, and reads `configs/demo_cameras.local.json` if it exists
(local, gitignored; falls back to built-in defaults if missing). To force plain indices instead:
`set DEMO_CAMS=0 1` (cmd) or `$env:DEMO_CAMS = "0 1"` (PowerShell) before launching.

The first run creates a virtual environment in `%LOCALAPPDATA%\bevfusion-demo-venv` (outside OneDrive; override with
`DEMO_VENV`) and installs `requirements.txt`. Extra arguments are passed through, e.g.
`scripts\run_demo.bat --log demo_log.csv --scenario scenarios\demo_full.json`.

Other sources (no cameras needed): `--synthetic 2`, `--video a.mp4 --video b.mp4`, `--images data/frames`, or one real
camera plus one virtual: `--cams 0 --video clip.mp4`. `python tools/live_demo.py --help` lists everything.

## Commands

| what | command |
|---|---|
| self-test, no hardware | `python tools/live_demo.py --selftest` (prints `SELFTEST PASS`) |
| preflight, READY / NOT READY | `python tools/live_demo.py --preflight --auto-cams` |
| scripted 90 s run, no window, no camera | `python tools/live_demo.py --synthetic 2 --scenario scenarios/demo_full.json --headless --record rehearsal.mp4` |
| same on the real cameras (real time) | `python tools/live_demo.py --auto-cams --scenario scenarios/demo_full.json --headless --realtime --log run.csv` |
| rehearsal with a window | `python tools/live_demo.py --synthetic 2 --scenario scenarios/demo_full.json` |
| real two-camera demo | `scripts\run_demo.bat` |
| end-to-end checks + report | `python tools/demo_e2e.py` (writes `results/tables/demo_selftest.csv`, `docs/demo_selftest_report.md`) |
| camera probe / exposure sweep | `python tools/camera_probe.py discover`, `... sweep --cams 1 --prop exposure` |

## Keys

| key | action |
|---|---|
| `f` `d` `g` `b` | fog, dark, glare, blur |
| `x` | drop (dead camera) |
| `0` | clear (no corruption) |
| `1`-`5` | set severity directly; `+` / `-` step it |
| `TAB` | which camera gets the corruption: camera 1, camera 2, ..., ALL |
| `F` (capital) or `m` | monitor fixes on/off (glare rule, haze rule, worst-camera cap) |
| `r` | start/stop recording |
| `s` | screenshot to `demo_shots/` |
| `h` | show/hide the key map |
| `q` or `ESC` | quit (closing the window also quits) |

Caps Lock changes the letters: `F` turns the fixes on/off, `f` is fog. Keep Caps Lock off.

## What is on screen

- Banner: **scene trust** gauge (0.5 line marked) and TRUSTED / UNTRUSTED (UNTRUSTED when scene trust < 0.5), the
  formula, and the note that consistency is fixed at 1.0.
- One panel per camera, labelled `CAMERA 1 (LAPTOP WEBCAM #0)` / `CAMERA 2 (EMEET C960 #1)`: **health** (number and bar),
  the **rules that fired** in plain words, and `REAL CAMERA`, `INJECTED: <corruption> (severity N)`, or `NO SIGNAL`
  (scored as a dead camera). A panel fed by a video/images/synthetic source says `VIRTUAL SOURCE (not a live camera)`.
- Footer: FPS, monitor ms per frame, fixes ON/OFF, "model input 256x704", what is injected where, and **UNCALIBRATED THRESHOLDS**.

Camera health is per camera. Scene trust combines the mean camera health with detection consistency; with one dead
camera of two (healthy other) it is 0.70 and stays TRUSTED. The worst-camera cap (fixes on) addresses that: 0.30.

## Confirmed camera setup (this laptop, tested 2026-11-30)

| | laptop webcam ("Integrated Webcam") | EMEET SmartCam C960 |
|---|---|---|
| OpenCV index | 0 | 1 (both can swap: the launcher re-identifies each run) |
| backend | DSHOW (MSMF also works) | DSHOW (MSMF also works) |
| format used | **YUY2** 1280x720 (refuses MJPG and 1920x1080) | **MJPG** 1280x720 |
| measured | ~30 FPS | ~30 FPS at 720p and at 1080p |
| both at once | ~30 FPS each, 0 failed reads | |

- **Identification.** Each index is asked for MJPG 1920x1080. The camera that delivers it is the EMEET; the other one is
  the laptop webcam. Windows names (`Get-PnpDevice -Class Camera`: "EMEET SmartCam C960", "Integrated Webcam") are
  printed as a cross-check. Overrides: `--laptop-index N`, `--emeet-index N`. Startup takes ~10 s because of the probe.
- **EMEET missing.** The demo still starts: that panel becomes `VIRTUAL: EMEET C960 NOT FOUND` (a synthetic scene,
  tagged `VIRTUAL SOURCE`), and the console says so. Same for a missing laptop webcam.
- **1080p.** `--size 1920x1080` (or `"size"` for `emeet` in the profile) ran at ~28 FPS with the monitor and a window. 720p is
  the default because the model input is 256x704 anyway.
- Windows can keep exposure settings a program changed. Avoid changing camera properties during the demo; the tools in
  `tools/camera_probe.py sweep` record the original values and restore them (auto-exposure back on).
- Real-camera **exposure** control: the EMEET honours manual exposure (brightness ~185 at 0 down to ~2 at -11). The
  laptop webcam goes black in manual exposure at every value, but its `brightness` / `gamma` properties work. Readbacks of
  these properties are unreliable on DSHOW. No lock-exposure option was added (see "Auto-exposure" below).

## Real-camera results (stand-ins, not the physical tests)

Run at 8 PM in a dim room. These approximate a covered lens and a bright window with camera properties; the physical tests
are in "Needs your hands". Fixes off unless stated; one camera alone, so scene trust = 0.6 x health + 0.4.

| stand-in | camera | brightness | health | rules fired | scene trust (1 cam) |
|---|---|---|---|---|---|
| exposure -4 / -5 / -6 / -7 | EMEET | 70 / 39 / 20 / 10 | 1.00 / 0.96 / 0.39 / 0.07 | none / too_dark / too_dark, low_contrast / + blurry | 1.00 / 0.98 / 0.64 / 0.44 UNTRUSTED |
| exposure -9 and below | EMEET | 3 to 2 | 0.00 | dead_camera | 0.40 UNTRUSTED |
| brightness -16 / -32 / -64 | laptop | 27 / 18 / 6 | 0.20 / 0.09 / 0.01 | too_dark, blurry, low_contrast | 0.52 / 0.46 UNTRUSTED / 0.41 UNTRUSTED |
| exposure 0 + brightness 64 + gamma 100 / 300 | EMEET | 226 / 248 | 0.74 / 0.10 | overexposed (+ low_contrast) | 0.85 / 0.46 UNTRUSTED |
| same, fixes on | EMEET | 226 / 248 | 0.00 | overexposed, glare (+ haze) | 0.30 UNTRUSTED |

Note the glare/overexposed stand-in needs an extreme push; ordinary exposure 0 (brightness ~185) does not fire anything.
In the dim evening room the laptop webcam alone scored 0.27-0.29 (blurry, low_contrast, too_dark) with nothing injected,
and the monitor reacts to the room, so **use a well-lit room**: the same camera scored 1.00 in a normal lit room.

Scenario `demo_full.json` on the real cameras (injection into the live feeds, 90 s, 28 FPS): dark 5, blur 3/5, fog with
fixes on, glare with fixes on, one dead camera and one camera dark all reached UNTRUSTED; fog 3-5 and glare 5 with fixes
off stayed TRUSTED (as in the offline results). With a dim laptop feed, scene trust was already 0.79 clean and the
one-camera cases flipped even with fixes off, because the other camera was already unhealthy. Under normal light expect
0.70 for those.

## Auto-exposure

Auto-exposure fights the "dark" and "glare" physical steps (it brightens a covered scene back up over a second or two).
Workaround: use the software injections (`d`, `g`) for the dark and glare steps on stage, and use a physical cover or
window only to show the monitor reacting to a real dead/overexposed feed. A `--lock-exposure` flag was not added: the
laptop webcam's manual exposure yields black frames, so a lock cannot be made to work on both cameras.

## Pre-demo checklist (one page)

1. Close the EMEET software (EMEET Studio / Link), turn off auto-framing / AI tracking, close Teams, Zoom and the Camera app.
2. Plug the EMEET into a direct USB port (not a hub), wait 5 s.
3. `python tools/live_demo.py --selftest` -> `SELFTEST PASS`.
4. `python tools/live_demo.py --preflight --auto-cams` -> `READY`, with laptop webcam and EMEET both found.
5. Light the room normally (clean health must read ~1.0 on both). One bright lamp or window reachable for the glare step.
6. Rehearse once with a window: `python tools/live_demo.py --auto-cams` ; press `d`, `5`, `0`, `b`, `0`, `x`, `0`.
7. Record test: press `r`, wait 5 s, press `r`; the console prints `saved ...: OK, N frames`; open the file in a player.
8. Fresh terminal: run `scripts\run_demo.bat` exactly as on stage. Keep Caps Lock off, click the window once for focus.
9. Stop with `q` (not by killing the terminal): the mp4 is only finalized on a clean exit. Safest fallback: `--codec mjpg`.

## Needs your hands (not testable without you at the machine)

- (a) Cover each lens for 5 s and uncover: expect `dead_camera` / too_dark, then recovery; see how fast auto-exposure reacts.
- (b) Point a camera at a bright window for 5 s: see whether overexposed / glare fire (and the health and scene trust).
- (c) Unplug and replug the EMEET for 5 s: expect `NO SIGNAL` on camera 2, then recovery within ~2-4 s (the code retries every 2 s;
  covered by a simulated-reconnect test, not by a real unplug).
- (d) One full watched run with a window and a 20-second test recording, played back in a real player.
- (e) Close the EMEET software and turn off auto-framing (the demo cannot check this).

## Troubleshooting

| symptom | fix |
|---|---|
| A panel shows NO SIGNAL | camera used by another app, or the EMEET software is holding it. Close those and restart. |
| `EMEET not found` and a VIRTUAL panel | close the EMEET software / other apps, try a direct USB port, or force with `--emeet-index N` |
| Wrong camera in the wrong role | `--laptop-index N --emeet-index M` |
| Window will not open, "no GUI" message | `opencv-python-headless` shadowed `opencv-python`. `pip uninstall -y opencv-python-headless opencv-python`, then `pip install opencv-python==4.11.0.86` in the demo venv. |
| Slow start | the camera probe takes ~10 s; MSMF can take several seconds to open. |
| Clean health is low on a real camera | room too dark: the monitor is judging the real picture. Turn the lights on. |
| The mp4 will not play | it is only finalized on a normal exit (`q`, window close, Ctrl+C). Use `--codec mjpg` (.avi, readable even if cut off; ~6 MB/s). |
| Window bigger than the screen | `--scale 1.0` (default fits the screen automatically). |
| Keys do nothing | click the demo window; check Caps Lock. |

## 90-second demo script

1. (0-10 s) Both cameras live, `REAL CAMERA`, scene trust high, TRUSTED. "Camera health per camera, scene trust for the whole system."
2. (10-35 s) Press `d`, then `5`: camera health falls, `too dark` fires, the banner flips. Press `0`. Press `b`, `5`: `blurry`. `0`. Press `f`, `4`: fog lowers contrast; point out the rules.
3. (35-50 s) Press `x` (or cover one lens). `camera dead` fires, health 0. "Scene trust only drops to about 0.7 and stays TRUSTED: the mean hides one dead camera." `0`.
4. (50-65 s) Press `g`, `5`. Be honest: with the default rules glare is mostly missed (health stays high). "A known gap: the glare rule exists, is off by default and uncalibrated."
5. (65-80 s) `TAB` to one camera, `x`, then `F`: the worst-camera cap pulls scene trust to 0.30, UNTRUSTED. `F` again to show the difference.
6. (80-90 s) `0`, end on the per-camera health values, `r` to stop recording, `q`.

## Results reproduced by the demo are not new evidence

The monitor thresholds are uncalibrated placeholders. The offline results on real nuScenes frames are in
`docs/presentation_adam.md` and `results/tables/`. Live behaviour depends on the room, the camera and its
auto-exposure, so do not quote live numbers as a result. The no-hardware checks are in `docs/demo_selftest_report.md`.
