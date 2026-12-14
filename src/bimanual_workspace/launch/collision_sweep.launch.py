"""Run the C++ MoveIt 2 collision sweep for one mounting configuration.

ros2 launch bimanual_workspace collision_sweep.launch.py separation:=0.6 toe_in_deg:=0 \
    samples_csv:=/tmp/samples.csv output_csv:=/tmp/moveit_flags.csv
(create samples_csv with: python -m bimanual_workspace.experiment --dump-config sep0.60_toe00 --dump-path /tmp/samples.csv)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from bimanual_workspace.mounting import Mounting
from bimanual_workspace.urdf_gen import generate_srdf, generate_urdf


def _setup(context):
    m = Mounting(float(LaunchConfiguration("separation").perform(context)), float(LaunchConfiguration("toe_in_deg").perform(context)))
    return [Node(
        package="bimanual_collision_cpp", executable="collision_sweep", output="screen",
        parameters=[{
            "robot_description": generate_urdf(m),
            "robot_description_semantic": generate_srdf(),
            "samples_csv": LaunchConfiguration("samples_csv").perform(context),
            "output_csv": LaunchConfiguration("output_csv").perform(context),
        }],
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("separation", default_value="0.6"),
        DeclareLaunchArgument("toe_in_deg", default_value="0.0"),
        DeclareLaunchArgument("samples_csv", default_value="/tmp/samples.csv"),
        DeclareLaunchArgument("output_csv", default_value="/tmp/moveit_flags.csv"),
        OpaqueFunction(function=_setup),
    ])
