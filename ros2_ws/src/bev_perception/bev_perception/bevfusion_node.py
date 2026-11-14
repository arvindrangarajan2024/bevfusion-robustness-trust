"""BEVFusion ROS 2 node.

Subscribes:  /cam/<CAM>/image_corrupted (x6), /cam/<CAM>/camera_info, /lidar/LIDAR_TOP/points, /tf
Publishes:   /bevfusion/detections  vision_msgs/Detection3DArray
             /bevfusion/markers     visualization_msgs/MarkerArray

Parameters:
  modality         camera | lidar | fused  (default: fused)
  repo_root        path to this repo, used to find third_party/ and checkpoints/
  score_threshold  minimum detection score (default: 0.1)
  image_topic      camera topic suffix (default: image_corrupted)
  lidar_frame      frame the boxes are published in (default: LIDAR_TOP)
"""
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Quaternion
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from bev_perception.model_wrapper import CLASSES, BEVFusionModel, FrameInput

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]

# One RViz colour per class (RGB in 0..1).
CLASS_COLORS = [
    (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.58, 0.4, 0.74),
    (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.5, 0.5, 0.5), (0.74, 0.74, 0.13), (0.09, 0.75, 0.81),
]


def yaw_to_quaternion(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2)))


def transform_to_matrix(t) -> np.ndarray:
    """geometry_msgs/TransformStamped → 4x4 matrix."""
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [p.x, p.y, p.z]
    return m


class BEVFusionNode(Node):
    def __init__(self):
        super().__init__("bevfusion")
        self.declare_parameter("modality", "fused")
        self.declare_parameter("repo_root", ".")
        self.declare_parameter("score_threshold", 0.1)
        self.declare_parameter("image_topic", "image_corrupted")
        self.declare_parameter("lidar_frame", "LIDAR_TOP")

        self.modality = self.get_parameter("modality").value
        self.lidar_frame = self.get_parameter("lidar_frame").value
        self.model = BEVFusionModel(
            self.modality,
            repo_root=self.get_parameter("repo_root").value,
            score_threshold=self.get_parameter("score_threshold").value,
        )
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.intrinsics = {}

        suffix = self.get_parameter("image_topic").value
        for cam in CAMERAS:
            self.create_subscription(CameraInfo, f"/cam/{cam}/camera_info",
                                     lambda m, c=cam: self.intrinsics.__setitem__(c, np.array(m.k).reshape(3, 3)), 10)

        subs = []
        if self.modality in ("camera", "fused"):
            subs += [Subscriber(self, Image, f"/cam/{c}/{suffix}", qos_profile=qos_profile_sensor_data) for c in CAMERAS]
        if self.modality in ("lidar", "fused"):
            subs.append(Subscriber(self, PointCloud2, "/lidar/LIDAR_TOP/points", qos_profile=qos_profile_sensor_data))
        # nuScenes cameras fire within ~40 ms of the LiDAR sweep.
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=10, slop=0.06)
        self.sync.registerCallback(self._on_frame)

        self.pub_det = self.create_publisher(Detection3DArray, "/bevfusion/detections", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/bevfusion/markers", 10)
        self.get_logger().info(f"BEVFusion ready (modality={self.modality})")

    def _on_frame(self, *msgs):
        n_cam = 6 if self.modality in ("camera", "fused") else 0
        img_msgs, rest = msgs[:n_cam], msgs[n_cam:]
        header = (img_msgs[0] if img_msgs else rest[0]).header

        try:
            cam_to_lidar = [transform_to_matrix(self.tf_buffer.lookup_transform(self.lidar_frame, c, rclpy.time.Time()))
                            for c in CAMERAS]
            lidar_to_ego = transform_to_matrix(self.tf_buffer.lookup_transform("base_link", self.lidar_frame, rclpy.time.Time()))
        except Exception as e:  # tf not yet available
            self.get_logger().warn(f"waiting for tf: {e}", throttle_duration_sec=2.0)
            return
        if n_cam and len(self.intrinsics) < 6:
            self.get_logger().warn("waiting for camera_info", throttle_duration_sec=2.0)
            return

        frame = FrameInput(
            images=[self.bridge.imgmsg_to_cv2(m, "bgr8") for m in img_msgs] or None,
            points=(np.array([list(p) for p in point_cloud2.read_points(rest[0], ("x", "y", "z", "intensity"), skip_nans=True)],
                             dtype=np.float32) if rest else None),
            cam_intrinsics=[self.intrinsics.get(c, np.eye(3)) for c in CAMERAS],
            cam_to_lidar=cam_to_lidar,
            lidar_to_ego=lidar_to_ego,
        )

        t0 = time.perf_counter()
        boxes = self.model.infer(frame)
        dt_ms = (time.perf_counter() - t0) * 1000
        self.get_logger().debug(f"{len(boxes)} boxes in {dt_ms:.1f} ms")

        header.frame_id = self.lidar_frame
        self.pub_det.publish(self._to_detections(header, boxes))
        self.pub_markers.publish(self._to_markers(header, boxes))

    def _to_detections(self, header, boxes) -> Detection3DArray:
        arr = Detection3DArray(header=header)
        for b in boxes:
            d = Detection3D(header=header)
            d.bbox.center.position = Point(x=b.center[0], y=b.center[1], z=b.center[2])
            d.bbox.center.orientation = yaw_to_quaternion(b.yaw)
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = b.size
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = CLASSES[b.label]
            hyp.hypothesis.score = b.score
            hyp.pose.pose = d.bbox.center
            d.results.append(hyp)
            arr.detections.append(d)
        return arr

    def _to_markers(self, header, boxes) -> MarkerArray:
        markers = MarkerArray()
        markers.markers.append(Marker(header=header, ns="bevfusion", action=Marker.DELETEALL))
        for i, b in enumerate(boxes):
            m = Marker(header=header, ns="bevfusion", id=i, type=Marker.CUBE, action=Marker.ADD)
            m.pose.position = Point(x=b.center[0], y=b.center[1], z=b.center[2])
            m.pose.orientation = yaw_to_quaternion(b.yaw)
            m.scale.x, m.scale.y, m.scale.z = b.size
            r, g, bl = CLASS_COLORS[b.label]
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, bl, 0.5
            m.lifetime.nanosec = 200_000_000
            markers.markers.append(m)
        return markers


def main(args=None):
    rclpy.init(args=args)
    node = BEVFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
