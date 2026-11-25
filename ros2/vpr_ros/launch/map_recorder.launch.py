"""Grabador de rutas.

  ros2 launch vpr_ros map_recorder.launch.py out_dir:=$HOME/rutas/campus split:=db
  ros2 launch vpr_ros map_recorder.launch.py out_dir:=$HOME/rutas/campus split:=query
  # en simulación, con la pose verdadera:
  ros2 launch vpr_ros map_recorder.launch.py out_dir:=... pose_topic:=/sim/ground_truth pose_type:=odom use_sim_time:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"out_dir": "", "split": "", "min_dist": "", "image_topic": "", "pose_topic": "", "pose_type": "",
        "origin_lat": "", "origin_lon": "", "compressed": ""}


def setup(context):
    params = [os.path.join(get_package_share_directory("vpr_ros"), "config", "map_recorder.yaml")]
    over = {}
    for k in ARGS:
        v = LaunchConfiguration(k).perform(context)
        if v:
            over[k] = float(v) if k in ("min_dist", "origin_lat", "origin_lon") else \
                (v.lower() == "true") if k == "compressed" else os.path.expanduser(v)
    over["use_sim_time"] = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    return [Node(package="vpr_ros", executable="map_recorder", name="map_recorder",
                 output="screen", parameters=params + [over])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] +
                             [DeclareLaunchArgument("use_sim_time", default_value="false"),
                              OpaqueFunction(function=setup)])
