"""Graba un recorrido del Panther como ruta (imágenes cada N metros y su posición).

Solo se suscribe. No publica nada y no toca los tópicos del Panther, así que
no cambia el flujo existente. Se lanza dos veces, una por recorrido:

  ros2 run vpr_ros map_recorder --ros-args -p out_dir:=~/rutas/campus -p split:=db \
      -p image_topic:=/zed/zed_node/left/image_rect_color -p pose_topic:=/fix -p pose_type:=fix
  ros2 run vpr_ros map_recorder --ros-args -p out_dir:=~/rutas/campus -p split:=query ...

pose_type:
  fix    sensor_msgs/NavSatFix (GNSS RTK). Pasa a metros con un origen común
         guardado en origin.json, o el de origin_lat/origin_lon.
  odom   nav_msgs/Odometry (odometría, SLAM o /sim/ground_truth). Los dos
         recorridos tienen que estar en el mismo marco.
A cada imagen se le asigna la última posición recibida, y se descarta si esa
posición es más vieja que max_pose_age segundos (tiempo de los mensajes).
"""
from __future__ import annotations

import math
import os
import signal

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, NavSatFix, NavSatStatus

from .conversions import compressed_to_rgb, image_to_rgb, latlon_to_xy
from .route_writer import RouteWriter, gnss_origin


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


class MapRecorder(Node):
    def __init__(self):
        super().__init__("map_recorder")
        self.declare_parameters("", [
            ("out_dir", ""), ("split", "db"), ("min_dist", 2.0),
            ("image_topic", "/zed/zed_node/left/image_rect_color"), ("compressed", False),
            ("pose_topic", "/fix"), ("pose_type", "fix"), ("max_pose_age", 0.5),
            ("origin_lat", math.nan), ("origin_lon", math.nan),
        ])
        g = lambda n: self.get_parameter(n).value
        if not g("out_dir"):
            raise RuntimeError("falta el parámetro out_dir")
        self.out_dir = os.path.expanduser(g("out_dir"))
        self.writer = RouteWriter(self.out_dir, g("split"), g("min_dist"))
        self.pose_type, self.max_age = g("pose_type"), g("max_pose_age")
        self.origin = None
        self.xy, self.t_pose = None, None
        if self.pose_type == "fix":
            self.create_subscription(NavSatFix, g("pose_topic"), self.on_fix, 10)
        elif self.pose_type == "odom":
            self.create_subscription(Odometry, g("pose_topic"), self.on_odom, 10)
        else:
            raise RuntimeError("pose_type debe ser fix u odom")
        msg_type = CompressedImage if g("compressed") else Image
        self.create_subscription(msg_type, g("image_topic"), self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f"grabando {g('split')} en {self.out_dir}: {g('image_topic')} cada "
                               f"{g('min_dist')} m, posición de {g('pose_topic')} ({self.pose_type})")

    def on_fix(self, msg: NavSatFix):
        if msg.status.status == NavSatStatus.STATUS_NO_FIX or math.isnan(msg.latitude):
            return
        if self.origin is None:
            self.origin = gnss_origin(self.out_dir, msg.latitude, msg.longitude,
                                      self.get_parameter("origin_lat").value, self.get_parameter("origin_lon").value)
            self.get_logger().info(f"origen GNSS {self.origin}")
        self.xy = latlon_to_xy(msg.latitude, msg.longitude, *self.origin)
        self.t_pose = stamp_s(msg)

    def on_odom(self, msg: Odometry):
        self.xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self.t_pose = stamp_s(msg)

    def on_image(self, msg):
        if self.xy is None:
            self.get_logger().warn("todavía no llega la posición", throttle_duration_sec=5.0)
            return
        if abs(stamp_s(msg) - self.t_pose) > self.max_age:
            self.get_logger().warn("la posición está desfasada de la imagen, se descarta el cuadro",
                                   throttle_duration_sec=5.0)
            return
        rgb = compressed_to_rgb(msg) if isinstance(msg, CompressedImage) else image_to_rgb(msg)
        if self.writer.offer(rgb, *self.xy):
            self.get_logger().info(f"cuadro {self.writer.count - 1} en ({self.xy[0]:.1f}, {self.xy[1]:.1f})")


def main():
    rclpy.init()
    node = MapRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # ros2 launch reenvía un segundo SIGINT al cerrar; sin esto interrumpe el cierre
        # con un KeyboardInterrupt a mitad de destroy_node.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.writer.close()
        print(f"{node.writer.count} cuadros guardados en {node.out_dir}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
