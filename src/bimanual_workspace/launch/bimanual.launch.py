import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from bimanual_workspace.mounting import Mounting
from bimanual_workspace.urdf_gen import generate_srdf, generate_urdf


def _setup(context):
    sep = float(LaunchConfiguration("separation").perform(context))
    toe = float(LaunchConfiguration("toe_in_deg").perform(context))
    samples = int(LaunchConfiguration("samples").perform(context))
    urdf = generate_urdf(Mounting(sep, toe))
    rviz_cfg = os.path.join(get_package_share_directory("bimanual_workspace"), "rviz", "bimanual.rviz")
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}], output="screen"),
        Node(package="bimanual_workspace", executable="viz_node", output="screen",
             parameters=[{"separation": sep, "toe_in_deg": toe, "samples": samples}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz_cfg], output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("separation", default_value="0.6", description="base separation [m]"),
        DeclareLaunchArgument("toe_in_deg", default_value="0.0", description="base toe-in [deg]"),
        DeclareLaunchArgument("samples", default_value="10000", description="joint samples"),
        OpaqueFunction(function=_setup),
    ])
