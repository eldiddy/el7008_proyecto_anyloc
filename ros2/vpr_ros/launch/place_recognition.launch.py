"""Nodo de reconocimiento de lugares.

  ros2 launch vpr_ros place_recognition.launch.py map_file:=$HOME/mapas/campus.pt
  ros2 launch vpr_ros place_recognition.launch.py map_file:=... method:=cls verifier:=sift-semejanza rate_hz:=0.5
  ros2 service call /place_recognition/localize std_srvs/srv/Trigger

Los argumentos que se dejan vacíos toman el valor de config/place_recognition.yaml.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"map_file": "", "method": "", "verifier": "", "image_topic": "", "rate_hz": "", "device": "",
        "min_inliers": "", "rerank_min_inliers": "", "top_n": "", "route_dir": "", "compressed": ""}


def setup(context):
    params = [os.path.join(get_package_share_directory("vpr_ros"), "config", "place_recognition.yaml")]
    over = {}
    for k in ARGS:
        v = LaunchConfiguration(k).perform(context)
        if v:
            over[k] = float(v) if k == "rate_hz" else int(v) if k in ("min_inliers", "rerank_min_inliers", "top_n") else \
                (v.lower() == "true") if k == "compressed" else os.path.expanduser(v)
    over["use_sim_time"] = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    return [Node(package="vpr_ros", executable="place_recognition", name="place_recognition",
                 output="screen", parameters=params + [over])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] +
                             [DeclareLaunchArgument("use_sim_time", default_value="false"),
                              OpaqueFunction(function=setup)])
