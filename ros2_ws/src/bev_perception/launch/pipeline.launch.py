"""Full pipeline: fault injector → BEVFusion → trust monitor (+ optional RViz).

  ros2 launch bev_perception pipeline.launch.py modality:=fused corruption:=fog severity:=3
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    repo_root = LaunchConfiguration("repo_root")
    args = [
        DeclareLaunchArgument("repo_root", default_value=os.environ.get("BEV_REPO_ROOT", os.getcwd()),
                              description="Path to the bevfusion-robustness-trust repo"),
        DeclareLaunchArgument("modality", default_value="fused", description="camera | lidar | fused"),
        DeclareLaunchArgument("corruption", default_value="none", description="none | fog | dark | glare | blur | drop"),
        DeclareLaunchArgument("severity", default_value="3", description="1..5"),
        DeclareLaunchArgument("rviz", default_value="true"),
    ]

    fault_injector = Node(
        package="fault_injector", executable="fault_injector_node", name="fault_injector",
        parameters=[{
            "corruption": LaunchConfiguration("corruption"),
            "severity": LaunchConfiguration("severity"),
            "config": [repo_root, "/configs/corruptions.yaml"],
        }],
    )
    bevfusion = Node(
        package="bev_perception", executable="bevfusion_node", name="bevfusion",
        parameters=[{"modality": LaunchConfiguration("modality"), "repo_root": repo_root}],
    )
    monitor = Node(
        package="trust_monitor", executable="monitor_node", name="trust_monitor",
        parameters=[{"config": [repo_root, "/configs/monitor.yaml"]}],
    )
    rviz = Node(package="rviz2", executable="rviz2", name="rviz2",
                condition=IfCondition(LaunchConfiguration("rviz")))

    return LaunchDescription(args + [fault_injector, bevfusion, monitor, rviz])
