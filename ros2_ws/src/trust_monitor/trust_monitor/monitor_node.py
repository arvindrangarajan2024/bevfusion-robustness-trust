"""Trust monitor node.

Subscribes:  /cam/<CAM>/image_corrupted (x6), /bevfusion/detections
Publishes:   /monitor/camera_health  Float32MultiArray (six values, in CAMERAS order)
             /monitor/scene_trust    Float32
             /monitor/status         DiagnosticArray (which rules fired)

Parameters:
  config      path to configs/monitor.yaml (optional)
  image_topic suffix of the camera topic   (default: image_corrupted; use image_raw for the webcam demo)
  rate_hz     publish rate                 (default: 10.0)
"""
import rclpy
import yaml
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray
from vision_msgs.msg import Detection3DArray

from trust_monitor import health

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


class TrustMonitor(Node):
    def __init__(self):
        super().__init__("trust_monitor")
        self.declare_parameter("config", "")
        self.declare_parameter("image_topic", "image_corrupted")
        self.declare_parameter("rate_hz", 10.0)

        cfg_path = self.get_parameter("config").value
        self.cfg = {}
        if cfg_path:
            with open(cfg_path) as f:
                self.cfg = yaml.safe_load(f) or {}
        window = {**health.DEFAULTS["scene_trust"], **self.cfg.get("scene_trust", {})}["consistency_window"]

        self.bridge = CvBridge()
        self.cam_health = {cam: None for cam in CAMERAS}
        self.consistency = health.DetectionConsistency(window)
        self.det_consistency = 1.0

        suffix = self.get_parameter("image_topic").value
        for cam in CAMERAS:
            self.create_subscription(
                Image, f"/cam/{cam}/{suffix}",
                lambda msg, c=cam: self._on_image(c, msg), qos_profile_sensor_data)
        self.create_subscription(Detection3DArray, "/bevfusion/detections", self._on_detections, 10)

        self.pub_health = self.create_publisher(Float32MultiArray, "/monitor/camera_health", 10)
        self.pub_trust = self.create_publisher(Float32, "/monitor/scene_trust", 10)
        self.pub_status = self.create_publisher(DiagnosticArray, "/monitor/status", 10)
        self.create_timer(1.0 / self.get_parameter("rate_hz").value, self._publish)

    def _on_image(self, cam: str, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.cam_health[cam] = health.camera_health(img, self.cfg)

    def _on_detections(self, msg: Detection3DArray):
        self.det_consistency = self.consistency.update(len(msg.detections))

    def _publish(self):
        seen = {c: h for c, h in self.cam_health.items() if h is not None}
        if not seen:
            return
        # A camera that has never published counts as dead (score 0).
        scores = [self.cam_health[c].score if self.cam_health[c] else 0.0 for c in CAMERAS]
        trust, untrusted = health.scene_trust(scores, self.det_consistency, self.cfg)

        self.pub_health.publish(Float32MultiArray(data=scores))
        self.pub_trust.publish(Float32(data=trust))

        diag = DiagnosticArray()
        diag.header.stamp = self.get_clock().now().to_msg()
        for cam in CAMERAS:
            h = self.cam_health[cam]
            st = DiagnosticStatus(name=f"camera/{cam}", hardware_id=cam)
            if h is None:
                st.level, st.message = DiagnosticStatus.STALE, "no frames"
            else:
                st.level = DiagnosticStatus.OK if not h.flags else DiagnosticStatus.WARN
                st.message = ",".join(h.flags) or "ok"
                st.values = [KeyValue(key="score", value=f"{h.score:.3f}"),
                             KeyValue(key="brightness", value=f"{h.brightness:.1f}"),
                             KeyValue(key="sharpness", value=f"{h.sharpness:.1f}"),
                             KeyValue(key="contrast", value=f"{h.contrast:.1f}")]
            diag.status.append(st)
        scene = DiagnosticStatus(name="scene_trust",
                                 level=DiagnosticStatus.ERROR if untrusted else DiagnosticStatus.OK,
                                 message="UNTRUSTED" if untrusted else "trusted")
        scene.values = [KeyValue(key="trust", value=f"{trust:.3f}"),
                        KeyValue(key="detection_consistency", value=f"{self.det_consistency:.3f}")]
        diag.status.append(scene)
        self.pub_status.publish(diag)


def main(args=None):
    rclpy.init(args=args)
    node = TrustMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
