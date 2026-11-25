"""Seguidor de ruta para recorrer el circuito del mundo simulado (pure pursuit).

Recorre una vez el rectángulo de la ruta (la calle del campus o las galerías
de la mina) y se detiene. Con `lateral_offset` el recorrido se desplaza hacia
el interior del circuito, para que la segunda pasada no vea exactamente las
mismas vistas (como pasa en la realidad cuando el robot no sigue la misma línea).

Publica en /panther/cmd_vel, la única entrada de movimiento del Panther,
pero solo después de recibir la pose verdadera de /sim/ground_truth, que
existe únicamente en la simulación. Con el robot real ese tópico no existe y
el nodo no publica nada. Además sim.launch.py limita el descubrimiento de
ROS 2 a la máquina local.
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


def rectangle(w, h, offset, step=0.5):
    """Puntos de la ruta (sentido antihorario), desplazada `offset` m hacia adentro."""
    corners = [(offset, offset), (w - offset, offset), (w - offset, h - offset), (offset, h - offset), (offset, offset)]
    pts = []
    for (x0, y0), (x1, y1) in zip(corners[:-1], corners[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        pts += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
    return pts + [corners[-1]]


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RouteFollower(Node):
    def __init__(self):
        super().__init__("route_follower")
        self.declare_parameters("", [
            ("width", 60.0), ("height", 30.0), ("lateral_offset", 0.0),
            ("speed", 1.0), ("lookahead", 2.0),
            ("cmd_vel_topic", "/panther/cmd_vel"), ("odom_topic", "/sim/ground_truth"),
        ])
        g = lambda n: self.get_parameter(n).value
        self.path = rectangle(g("width"), g("height"), g("lateral_offset"))
        self.speed, self.lookahead = g("speed"), g("lookahead")
        self.idx = 0
        self.pub = self.create_publisher(Twist, g("cmd_vel_topic"), 10)
        self.create_subscription(Odometry, g("odom_topic"), self.on_odom, 10)
        self.done = False
        self.moving = False          # pasa a True con la primera pose simulada
        self.get_logger().info(f"ruta de {len(self.path)} puntos, offset {g('lateral_offset')} m")

    def on_odom(self, msg):
        if self.done:
            return
        self.moving = True
        p = msg.pose.pose.position
        yaw = yaw_from_quat(msg.pose.pose.orientation)
        # avanzar el índice hasta el primer punto a más de `lookahead`
        while self.idx < len(self.path) - 1 and math.hypot(self.path[self.idx][0] - p.x,
                                                           self.path[self.idx][1] - p.y) < self.lookahead:
            self.idx += 1
        tx, ty = self.path[self.idx]
        dist = math.hypot(tx - p.x, ty - p.y)
        if self.idx == len(self.path) - 1 and dist < 0.5:
            self.pub.publish(Twist())
            self.done = True
            self.get_logger().info("ruta completada")
            return
        # pure pursuit: curvatura = 2 sin(alpha) / L
        alpha = math.atan2(ty - p.y, tx - p.x) - yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        cmd = Twist()
        cmd.linear.x = self.speed if abs(alpha) < 1.0 else 0.2      # frena en curvas cerradas
        cmd.angular.z = max(-1.0, min(1.0, 2 * cmd.linear.x * math.sin(alpha) / max(dist, 0.5)))
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = RouteFollower()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.moving and rclpy.ok():
            node.pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
