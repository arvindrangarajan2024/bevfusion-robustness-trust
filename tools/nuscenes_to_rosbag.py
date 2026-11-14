"""Convert nuScenes (mini or a val subset) into a ROS 2 bag that matches docs/topics.md.

  python tools/nuscenes_to_rosbag.py --dataroot data/nuscenes --version v1.0-mini --out rosbags/mini
  python tools/nuscenes_to_rosbag.py ... --scenes scene-0061 scene-0103   # subset

Run this on the ROS 2 Humble machine (it needs rclpy, rosbag2_py, cv_bridge).
It writes keyframes only (2 Hz, the frames that have ground-truth annotations), so every
message in the bag can be scored against nuScenes ground truth.

Topics written:
  /cam/<CAM>/image_raw, /cam/<CAM>/camera_info, /lidar/LIDAR_TOP/points, /tf, /tf_static
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


def to_stamp(ts_us: int):
    from builtin_interfaces.msg import Time
    return Time(sec=int(ts_us // 1_000_000), nanosec=int((ts_us % 1_000_000) * 1000))


def make_tf(parent: str, child: str, translation, rotation_wxyz, stamp):
    from geometry_msgs.msg import TransformStamped
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, translation)
    w, x, y, z = map(float, rotation_wxyz)
    t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z = w, x, y, z
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", default="data/nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--scenes", nargs="*", default=None, help="scene names; default is all scenes in the version")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import cv2
    import rosbag2_py
    from cv_bridge import CvBridge
    from nuscenes.nuscenes import NuScenes
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import CameraInfo, PointField
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    from tf2_msgs.msg import TFMessage

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)
    bridge = CvBridge()

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=args.out, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics = {"/tf": "tf2_msgs/msg/TFMessage", "/tf_static": "tf2_msgs/msg/TFMessage",
              "/lidar/LIDAR_TOP/points": "sensor_msgs/msg/PointCloud2"}
    for cam in CAMERAS:
        topics[f"/cam/{cam}/image_raw"] = "sensor_msgs/msg/Image"
        topics[f"/cam/{cam}/camera_info"] = "sensor_msgs/msg/CameraInfo"
    for name, typ in topics.items():
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format="cdr"))

    def write(topic, msg, ts_us):
        writer.write(topic, serialize_message(msg), int(ts_us * 1000))

    scenes = [s for s in nusc.scene if args.scenes is None or s["name"] in args.scenes]
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(["x", "y", "z", "intensity"])]

    for scene in scenes:
        print(f"{scene['name']}: {scene['description']}")
        token = scene["first_sample_token"]
        static_done = False
        while token:
            sample = nusc.get("sample", token)
            lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            ts = lidar_sd["timestamp"]
            stamp = to_stamp(ts)

            # Ego pose: map → base_link (per frame)
            ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
            write("/tf", TFMessage(transforms=[make_tf("map", "base_link", ego["translation"], ego["rotation"], stamp)]), ts)

            # Sensor extrinsics: base_link → sensor (static within a scene)
            if not static_done:
                tfs = []
                for ch in ["LIDAR_TOP", *CAMERAS]:
                    sd = nusc.get("sample_data", sample["data"][ch])
                    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
                    tfs.append(make_tf("base_link", ch, cs["translation"], cs["rotation"], stamp))
                write("/tf_static", TFMessage(transforms=tfs), ts)
                static_done = True

            # LiDAR (stored as N x 5: x, y, z, intensity, ring)
            pts = np.fromfile(Path(args.dataroot) / lidar_sd["filename"], dtype=np.float32).reshape(-1, 5)[:, :4]
            cloud = point_cloud2.create_cloud(Header(stamp=stamp, frame_id="LIDAR_TOP"), fields, pts)
            write("/lidar/LIDAR_TOP/points", cloud, ts)

            # Cameras
            for cam in CAMERAS:
                sd = nusc.get("sample_data", sample["data"][cam])
                cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
                img = cv2.imread(str(Path(args.dataroot) / sd["filename"]))
                cam_stamp = to_stamp(sd["timestamp"])
                img_msg = bridge.cv2_to_imgmsg(img, encoding="bgr8")
                img_msg.header = Header(stamp=cam_stamp, frame_id=cam)
                write(f"/cam/{cam}/image_raw", img_msg, sd["timestamp"])
                info = CameraInfo(header=img_msg.header, height=img.shape[0], width=img.shape[1])
                info.k = [float(v) for v in np.asarray(cs["camera_intrinsic"]).flatten()]
                write(f"/cam/{cam}/camera_info", info, sd["timestamp"])

            token = sample["next"]

    writer = None  # Humble's SequentialWriter flushes and closes when released
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
