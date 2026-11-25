"""Odometría LiDAR con KISS-ICP, para tener la pose del robot sin GNSS (mina).

KISS-ICP (Vizzo et al., IEEE RA-L 2023) registra cada barrido contra un mapa
local de vóxeles con ICP punto a punto y un umbral adaptativo. No usa IMU ni
cierre de lazo, así que acumula deriva; a cambio es simple, robusto y se
instala con pip (`pip install kiss-icp`). Es la alternativa a LIO-SAM cuando
este no está disponible.

Se suscribe a la nube del Ouster y publica la pose en /kiss_icp/odometry
(marco odom, origen en la primera nube). Solo lee y publica sus propios
tópicos, igual que el nodo de localización.

  ros2 run anyloc_sim lidar_odometry --ros-args -p use_sim_time:=true
"""
import numpy as np
import rclpy
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class LidarOdometry(Node):
    def __init__(self):
        super().__init__("lidar_odometry")
        self.declare_parameters("", [
            ("points_topic", "/ouster/points"), ("odom_topic", "/kiss_icp/odometry"),
            ("min_range", 1.0), ("max_range", 60.0), ("voxel_size", 0.5),
            ("odom_frame", "odom"), ("child_frame", "lidar_link"),
        ])
        g = lambda n: self.get_parameter(n).value
        cfg = KISSConfig()
        cfg.data.min_range, cfg.data.max_range = g("min_range"), g("max_range")
        cfg.data.deskew = False                   # la nube simulada no trae tiempo por punto
        cfg.mapping.voxel_size = g("voxel_size")  # galerías de 5 m: vóxel más fino que el de exteriores
        self.icp = KissICP(cfg)
        self.frames = (g("odom_frame"), g("child_frame"))
        self.pub = self.create_publisher(Odometry, g("odom_topic"), 10)
        # QoS de sensores (best effort, guarda las últimas 5): si el registro se atrasa, se pierden nubes viejas
        self.create_subscription(PointCloud2, g("points_topic"), self.on_cloud, qos_profile_sensor_data)
        self.n = 0

    def on_cloud(self, msg):
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]           # los rayos sin retorno vienen como inf
        if len(pts) < 100:
            return
        self.icp.register_frame(pts, np.zeros(len(pts)))
        pose = self.icp.last_pose
        odom = Odometry()
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id, odom.child_frame_id = self.frames
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = pose[:3, 3]
        q = Rotation.from_matrix(pose[:3, :3]).as_quat()   # x, y, z, w
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        self.pub.publish(odom)
        self.n += 1
        if self.n % 100 == 0:
            self.get_logger().info(f"{self.n} barridos, pose ({pose[0, 3]:.1f}, {pose[1, 3]:.1f})")


def main():
    rclpy.init()
    node = LidarOdometry()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
