# Optional: the same demo through ROS 2 (UNTESTED)

**Status: not run.** ROS 2 Humble needs Ubuntu 22.04 and was not available on the Windows machine this was written
on, so nothing below has been executed and `colcon build` has not been run. The primary demo is
`tools/live_demo.py` (see `docs/DEMO.md`); this path is only an optional wrapper around the same code.

## What already exists

| node | subscribes | publishes | notes |
|---|---|---|---|
| `fault_injector_node` (package `fault_injector`) | `/cam/<CAM>/image_raw` x6 | `/cam/<CAM>/image_corrupted` x6 | calls `fault_injector.corruptions.apply`. Parameters `corruption`, `severity`, `cameras`, `drop_cameras`; change them live with `ros2 param set /fault_injector corruption fog`. |
| `monitor_node` (package `trust_monitor`) | `/cam/<CAM>/image_corrupted` x6 (or `image_raw` with `image_topic:=image_raw`), `/bevfusion/detections` | `/monitor/camera_health`, `/monitor/scene_trust`, `/monitor/status` | calls `trust_monitor.health.camera_health` / `scene_trust`. |

Both nodes import the same shared modules as `tools/live_demo.py`, so the corruption and monitor logic is identical.
Python syntax of both nodes compiles (checked), and `setup.py` / `package.xml` declare the entry points.

Differences from `live_demo.py` that you should know about:

- The nodes do **not** resize frames to 256x704; they corrupt and score whatever size arrives. Publish 256x704 frames
  (or resize in your source) if you want identical numbers.
- The monitor node always expects six cameras (`CAMERAS`) and scores a camera that never published as dead (0.0).
  With one webcam, five cameras are dead and scene trust will be low. Workaround without changing code: relay the
  one stream onto all six `/cam/<CAM>/image_raw` topics (see below).
- `monitor_node` has no switch for the three fixes. Pass a config with `config:=<path>`; use
  `configs/monitor_fixes.yaml` for fixes on and `configs/monitor.yaml` for off.
- There is no detector in this demo, so no `/bevfusion/detections`; the node then keeps detection consistency at 1.0.

## Steps (Ubuntu 22.04, WSL2 or Docker)

1. Install ROS 2 Humble and the camera/image packages:
   `sudo apt install ros-humble-desktop ros-humble-v4l2-camera ros-humble-image-publisher python3-colcon-common-extensions`
2. Build only the two packages:
   `cd ros2_ws && colcon build --symlink-install --packages-select fault_injector trust_monitor && source install/setup.bash`
3. Source of images, one of:
   - **Video file (easiest, no camera passthrough):**
     `ros2 run image_publisher image_publisher_node demo_clip.mp4 --ros-args -r image_raw:=/cam/CAM_FRONT/image_raw`
   - **nuScenes-mini rosbag:** `python tools/nuscenes_to_rosbag.py --dataroot data/nuscenes --version v1.0-mini --out rosbags/mini`
     then `ros2 bag play rosbags/mini`.
   - **USB webcam:** `ros2 run v4l2_camera v4l2_camera_node --ros-args -p video_device:=/dev/video0 -r image_raw:=/cam/CAM_FRONT/image_raw`
4. If you only have one stream, relay it to the other five topics, for example with `topic_tools`:
   `for c in CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do ros2 run topic_tools relay /cam/CAM_FRONT/image_raw /cam/$c/image_raw & done`
5. Start the nodes:
   `ros2 run fault_injector fault_injector_node --ros-args -p config:=configs/corruptions.yaml`
   `ros2 run trust_monitor monitor_node --ros-args -p config:=configs/monitor.yaml`
6. Inject and watch:
   `ros2 param set /fault_injector corruption dark` then `ros2 param set /fault_injector severity 5`
   `ros2 topic echo /monitor/scene_trust`, `ros2 topic echo /monitor/status`

## Webcam passthrough on Windows (the part most likely to need work)

- **WSL2 + usbipd-win:** in an administrator PowerShell, `usbipd list`, then `usbipd bind --busid <ID>`, then
  `usbipd attach --wsl --busid <ID>`. The stock WSL2 kernel does not include the UVC (webcam) driver, so you will
  probably need a custom kernel with `CONFIG_USB_VIDEO_CLASS` and V4L2 enabled before `/dev/video0` appears. This is
  the likely blocker; the video-file and rosbag sources avoid it.
- **Docker:** `docker run --rm -it --device /dev/video0 osrf/ros:humble-desktop` works on a Linux host. Docker Desktop
  on Windows runs inside WSL2, so it has the same USB limits as above.

## Not done / future work

Running BEVFusion inside ROS 2 live is out of scope here. The BEVFusion node and its model wrapper are separate
and were not touched.
