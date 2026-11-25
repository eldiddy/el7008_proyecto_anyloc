"""LIO-SAM sin GNSS (Ouster + IMU) para la mina simulada.

Se lanza junto a sim.launch.py. Publica la pose del robot en
/lio_sam/mapping/odometry (marco odom), que reemplaza al GNSS cuando se
arma el mapa de lugares bajo tierra:

  ros2 launch anyloc_sim sim.launch.py world:=mine follow:=true record:=bags/mine_A slam:=true
  # o por separado, sobre una simulación ya corriendo:
  ros2 launch anyloc_sim slam.launch.py

LIO-SAM no viene con ROS; ros2/setup_ws.sh lo clona y le aplica
ros2/third_party/lio_sam_jazzy.patch para compilar en Jazzy.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from anyloc_sim.make_panther import OUSTER

LIDAR_Z = OUSTER[2] + 0.036          # origen del haz sobre body_link (= base_link del simulador)


def generate_launch_description():
    default = os.path.join(get_package_share_directory("anyloc_sim"), "config", "lio_sam_sim.yaml")
    params = LaunchConfiguration("params_file")
    static_tf = [("map", "odom", "0.0"),
                 ("base_link", "lidar_link", f"{LIDAR_Z:.4f}")]         # Ouster sobre el centro del robot
    nodes = [Node(package="tf2_ros", executable="static_transform_publisher", output="screen",
                  arguments=["--frame-id", parent, "--child-frame-id", child, "--z", z],
                  parameters=[{"use_sim_time": True}]) for parent, child, z in static_tf]
    for exe in ("imuPreintegration", "imageProjection", "featureExtraction", "mapOptimization"):
        nodes.append(Node(package="lio_sam", executable=f"lio_sam_{exe}", name=f"lio_sam_{exe}",
                          parameters=[params], output="screen"))
    return LaunchDescription([DeclareLaunchArgument("params_file", default_value=default)] + nodes)
