"""Nodo ROS 2 de reconocimiento de lugares (AnyLoc, CLS, VLAD-SIFT o BoVW, con re-ranking).

Solo lee la imagen de la cámara y publica en sus propios tópicos. No publica
movimiento ni se suscribe a nada del Panther, así que no cambia el flujo
existente y /panther/cmd_vel sigue siendo la única salida de movimiento.

Publica:
  ~/result        std_msgs/String con un JSON: método, mejor candidato (imagen,
                  x, y, similitud, inliers), los N candidatos y los tiempos.
  ~/position      geometry_msgs/PointStamped con la posición del lugar
                  reconocido, solo si el mejor candidato tiene al menos
                  min_inliers inliers (o siempre si verifier = none).
  ~/debug_image   sensor_msgs/Image bgr8: consulta, candidatos y líneas de
                  inliers. Solo se arma si alguien está suscrito.
Servicio:
  ~/localize      std_srvs/Trigger: ubica la última imagen y responde el JSON.

Con rate_hz > 0 además localiza periódicamente, solo si llegó una imagen
nueva. Parámetros en config/place_recognition.yaml.
"""
from __future__ import annotations

import json
import signal

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from vpr.localizer import Localizer
from vpr.rerank import RerankParams

from .conversions import bgr_fields, compressed_to_rgb, image_to_rgb


class PlaceRecognition(Node):
    def __init__(self):
        super().__init__("place_recognition")
        self.declare_parameters("", [
            ("map_file", ""), ("route_dir", ""),
            ("method", "anyloc"), ("verifier", "xfeat-fundamental"), ("top_n", 10),
            ("device", "cuda"), ("min_inliers", 15), ("rerank_min_inliers", 0),
            ("image_topic", "/zed/zed_node/left/image_rect_color"), ("compressed", False),
            ("rate_hz", 0.0), ("max_image_age", 2.0), ("frame_id", "map"), ("debug_candidates", 5),
        ])
        g = lambda n: self.get_parameter(n).value
        if not g("map_file"):
            raise RuntimeError("falta el parámetro map_file")
        self.get_logger().info(f"cargando {g('map_file')} con {g('method')} + {g('verifier')} en {g('device')}")
        self.loc = Localizer(g("map_file"), g("method"), g("verifier"), g("top_n"), g("device"),
                             RerankParams(), g("route_dir") or None,
                             rerank_min_inliers=g("rerank_min_inliers"))
        self.get_logger().info(f"mapa con {len(self.loc.db_names)} lugares listo ({self.loc.device})")
        self.min_inliers = g("min_inliers")
        self.last_msg = self.done_msg = None
        self.n_done = 0

        msg_type = CompressedImage if g("compressed") else Image
        self.create_subscription(msg_type, g("image_topic"), self.on_image, qos_profile_sensor_data)
        self.pub_result = self.create_publisher(String, "~/result", 10)
        self.pub_pos = self.create_publisher(PointStamped, "~/position", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", 1)
        self.create_service(Trigger, "~/localize", self.on_localize)
        if g("rate_hz") > 0:
            self.create_timer(1.0 / g("rate_hz"), self.on_timer)

    def on_image(self, msg):
        self.last_msg = msg                       # solo se guarda el último cuadro

    def on_timer(self):
        if self.last_msg is not None and self.last_msg is not self.done_msg:
            self.run_once()

    def run_once(self) -> dict | None:
        msg = self.last_msg
        if msg is None:
            self.get_logger().warn("todavía no llega ninguna imagen", throttle_duration_sec=5.0)
            return None
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if age > self.get_parameter("max_image_age").value:
            self.get_logger().warn(f"la última imagen tiene {age:.1f} s, no se localiza", throttle_duration_sec=5.0)
            return None
        self.done_msg = msg
        rgb = compressed_to_rgb(msg) if isinstance(msg, CompressedImage) else image_to_rgb(msg)
        r = self.loc.localize(rgb, query_id=self.n_done)
        self.n_done += 1
        accepted = self.loc.verifier == "none" or r.best["inliers"] >= self.min_inliers
        out = json.loads(r.to_json())
        out.update({"stamp": stamp, "accepted": accepted, "min_inliers": self.min_inliers})
        self.pub_result.publish(String(data=json.dumps(out)))
        if accepted:
            p = PointStamped()
            p.header.stamp = msg.header.stamp
            p.header.frame_id = self.get_parameter("frame_id").value
            p.point.x, p.point.y = r.best["x"], r.best["y"]
            self.pub_pos.publish(p)
        if self.pub_debug.get_subscription_count() > 0:
            dbg = Image(**bgr_fields(self.loc.debug_image(rgb, r, self.get_parameter("debug_candidates").value)))
            dbg.header = msg.header
            self.pub_debug.publish(dbg)
        b = r.best
        self.get_logger().info(f"lugar {b['image']} en ({b['x']:.1f}, {b['y']:.1f}), {b['inliers']} inliers, "
                               f"aceptado={accepted}, {r.ms['total']:.0f} ms")
        return out

    def on_localize(self, request, response):
        out = self.run_once()
        response.success = bool(out and out["accepted"])
        response.message = "sin imagen reciente" if out is None else json.dumps(out)
        return response


def main():
    rclpy.init()
    node = PlaceRecognition()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # ros2 launch reenvía un segundo SIGINT al cerrar; sin esto interrumpe el cierre
        # con un KeyboardInterrupt a mitad de destroy_node.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
