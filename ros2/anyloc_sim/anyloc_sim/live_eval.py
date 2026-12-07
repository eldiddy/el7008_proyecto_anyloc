"""Mide en vivo el error de localización del nodo de vpr_ros dentro de la simulación.

Escucha los resultados de place_recognition (~/result, JSON con la posición
del lugar reconocido en best.x, best.y) y la pose verdadera del simulador. Para cada
localización calcula la distancia entre la posición estimada y la real en el
instante de la imagen, la guarda en un CSV y al cerrar imprime un resumen.

  ros2 run anyloc_sim live_eval --ros-args -p out:=live_eval.csv -p use_sim_time:=true

Solo lee tópicos; no publica nada.
"""
import bisect
import csv
import json
import math
import signal

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


class LiveEval(Node):
    def __init__(self):
        super().__init__("live_eval")
        self.declare_parameters("", [
            ("result_topic", "/place_recognition/result"), ("gt_topic", "/sim/ground_truth"),
            ("out", "live_eval.csv"), ("radius", 5.0),
        ])
        g = lambda n: self.get_parameter(n).value
        self.radius = g("radius")
        self.t_gt, self.xy_gt = [], []
        self.rows = []
        self.last_stamp = None
        self.file = open(g("out"), "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["stamp", "gt_x", "gt_y", "est_x", "est_y", "error_m", "accepted", "inliers", "ms_total"])
        self.create_subscription(Odometry, g("gt_topic"), self.on_gt, 50)
        self.create_subscription(String, g("result_topic"), self.on_result, 10)

    def on_gt(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.t_gt.append(t)
        self.xy_gt.append((msg.pose.pose.position.x, msg.pose.pose.position.y))

    def on_result(self, msg):
        res = json.loads(msg.data)
        # el nodo puede volver a localizar el mismo cuadro si la cámara no publica otro: se cuenta una vez
        if not self.t_gt or res["stamp"] == self.last_stamp:
            return
        self.last_stamp = res["stamp"]
        i = min(bisect.bisect_left(self.t_gt, res["stamp"]), len(self.t_gt) - 1)
        gx, gy = self.xy_gt[i]
        ex, ey = res["best"]["x"], res["best"]["y"]
        err = math.hypot(ex - gx, ey - gy)
        row = [f"{res['stamp']:.2f}", f"{gx:.2f}", f"{gy:.2f}", f"{ex:.2f}", f"{ey:.2f}", f"{err:.2f}",
               int(res["accepted"]), res["best"]["inliers"], f"{res['ms']['total']:.0f}"]
        self.csv.writerow(row)
        self.file.flush()
        self.rows.append((err, res["accepted"]))
        self.get_logger().info(f"error {err:.1f} m (aceptado={res['accepted']})")

    def summary(self):
        if not self.rows:
            return "sin localizaciones"
        err = np.array([r[0] for r in self.rows])
        acc = np.array([r[1] for r in self.rows], bool)
        txt = (f"{len(err)} localizaciones | dentro de {self.radius:.0f} m: {100 * np.mean(err <= self.radius):.1f}% | "
               f"error mediano {np.median(err):.1f} m")
        if acc.any():
            txt += (f" | aceptadas por la verificación: {100 * acc.mean():.1f}%, de ellas dentro de "
                    f"{self.radius:.0f} m: {100 * np.mean(err[acc] <= self.radius):.1f}%")
        return txt


def main():
    rclpy.init()
    node = LiveEval()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # ros2 launch reenvía un segundo SIGINT al cerrar; sin esto interrumpe el cierre
        # con un KeyboardInterrupt a mitad de destroy_node.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print(node.summary(), flush=True)
        node.file.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
