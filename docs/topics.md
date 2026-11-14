# ROS 2 interface

Every node uses these names. If you change one, update it here and in `pipeline.launch.py`.

## Inputs (replayed from the nuScenes bag)

| Topic | Type | Notes |
|---|---|---|
| `/cam/CAM_FRONT/image_raw` | `sensor_msgs/Image` | Six cameras in total: |
| `/cam/CAM_FRONT_RIGHT/image_raw` | `sensor_msgs/Image` | |
| `/cam/CAM_FRONT_LEFT/image_raw` | `sensor_msgs/Image` | |
| `/cam/CAM_BACK/image_raw` | `sensor_msgs/Image` | |
| `/cam/CAM_BACK_LEFT/image_raw` | `sensor_msgs/Image` | |
| `/cam/CAM_BACK_RIGHT/image_raw` | `sensor_msgs/Image` | |
| `/cam/<CAM>/camera_info` | `sensor_msgs/CameraInfo` | Intrinsics |
| `/lidar/LIDAR_TOP/points` | `sensor_msgs/PointCloud2` | x, y, z, intensity |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | Sensor extrinsics + ego pose |

## Fault injector

It subscribes to `/cam/<CAM>/image_raw` and publishes `/cam/<CAM>/image_corrupted`.
With `corruption:=none` it passes images through unchanged, so the downstream nodes always read `image_corrupted`.

## Outputs

| Topic | Type | Publisher |
|---|---|---|
| `/bevfusion/detections` | `vision_msgs/Detection3DArray` | `bev_perception` |
| `/bevfusion/markers` | `visualization_msgs/MarkerArray` | `bev_perception` |
| `/monitor/camera_health` | `std_msgs/Float32MultiArray` | `trust_monitor`: six values in [0, 1], in the camera order above |
| `/monitor/scene_trust` | `std_msgs/Float32` | `trust_monitor`: one value in [0, 1] |
| `/monitor/status` | `diagnostic_msgs/DiagnosticArray` | `trust_monitor`: which rule fired, for logging |

## Detection classes (nuScenes, 10)

car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone
