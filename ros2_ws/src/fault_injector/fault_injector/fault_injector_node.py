"""Fault injector node.

Subscribes to /cam/<CAM>/image_raw and republishes /cam/<CAM>/image_corrupted.

Parameters:
  corruption    none | fog | dark | glare | blur | drop   (default: none, which passes images through)
  severity      1..5                                     (default: 3)
  cameras       cameras to corrupt                        (default: all six)
  drop_cameras  cameras to black out when corruption=drop  (default: [CAM_FRONT])
  config        path to configs/corruptions.yaml          (optional; built-in defaults otherwise)

You can change parameters live, e.g.:
  ros2 param set /fault_injector corruption fog
"""
import rclpy
import yaml
from cv_bridge import CvBridge
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from fault_injector import corruptions

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


class FaultInjector(Node):
    def __init__(self):
        super().__init__("fault_injector")
        self.declare_parameter("corruption", "none")
        self.declare_parameter("severity", 3)
        self.declare_parameter("cameras", CAMERAS)
        self.declare_parameter("drop_cameras", ["CAM_FRONT"])
        self.declare_parameter("config", "")

        cfg_path = self.get_parameter("config").value
        self.params = {}
        if cfg_path:
            with open(cfg_path) as f:
                self.params = yaml.safe_load(f) or {}

        self.bridge = CvBridge()
        self._pubs = {}
        for cam in CAMERAS:
            self._pubs[cam] = self.create_publisher(
                Image, f"/cam/{cam}/image_corrupted", qos_profile_sensor_data)
            self.create_subscription(
                Image, f"/cam/{cam}/image_raw",
                lambda msg, c=cam: self._on_image(c, msg), qos_profile_sensor_data)

        self.add_on_set_parameters_callback(self._validate)
        self.get_logger().info(self._describe())

    def _validate(self, params):
        for p in params:
            if p.name == "corruption" and p.value not in corruptions.CORRUPTIONS:
                return SetParametersResult(successful=False, reason=f"unknown corruption {p.value}")
            if p.name == "severity" and not 1 <= int(p.value) <= 5:
                return SetParametersResult(successful=False, reason="severity must be 1..5")
        return SetParametersResult(successful=True)

    def _describe(self):
        return (f"corruption={self.get_parameter('corruption').value} "
                f"severity={self.get_parameter('severity').value}")

    def _on_image(self, cam: str, msg: Image):
        corruption = self.get_parameter("corruption").value
        targets = (self.get_parameter("drop_cameras").value if corruption == "drop"
                   else self.get_parameter("cameras").value)
        if corruption == "none" or cam not in targets:
            self._pubs[cam].publish(msg)
            return
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        out = corruptions.apply(img, corruption, int(self.get_parameter("severity").value), self.params)
        out_msg = self.bridge.cv2_to_imgmsg(out, encoding="bgr8")
        out_msg.header = msg.header  # keep the original timestamp so sync and evaluation still line up
        self._pubs[cam].publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = FaultInjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
