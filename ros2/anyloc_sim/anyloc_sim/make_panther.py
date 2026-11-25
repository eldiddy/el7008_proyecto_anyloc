"""Genera el SDF del Husarion Panther con el setup de sensores del proyecto.

Geometría, masas y mallas salen de la descripción oficial de Husarion
(husarion_ugv_description, ruedas WH01) y la cámara de zed-ros2-description
(Stereolabs). En vez de ros2_control se usa el plugin DiffDrive de Gazebo
con las cuatro ruedas (skid steer), que basta para mover el robot por la
ruta y no necesita controladores extra.

Sensores (perfil "vpr", el que pide R3 "Panther con Zed"):
  ZED X frontal   cámaras izquierda y derecha (base 12 cm), profundidad e IMU
  GNSS            NavSatFix, hace de GNSS RTK para el ground truth
Perfil "full" (plataforma completa del enunciado, "Panther + Zed x 2 + Ouster"):
  agrega una segunda ZED X mirando hacia atrás y un Ouster OS1-32.

Los tópicos se nombran como los publica el robot real (wrapper de la ZED y
driver de Ouster), así los nodos se configuran igual en simulación:
  /zed/zed_node/left/image_rect_color (+ camera_info), /zed/zed_node/right/...
  /zed/zed_node/depth/depth_registered, /zed/zed_node/imu/data
  /fix, /ouster/points, /ouster/imu, /zed_rear/zed_node/left/image_rect_color
  /panther/cmd_vel (entrada), /panther/odometry/wheels, /sim/ground_truth

Uso: python3 make_panther.py --sensors full --out panther.sdf
"""
import argparse
import math

# --- Panther (husarion_ugv_description, panther_macro + WH01.yaml) --------
WHEEL_R = 0.1825             # radio de rueda (m)
WHEEL_W = 0.14
WHEELBASE = 0.44             # distancia entre ejes
WHEEL_Y = 0.2575 + 0.091     # mount_point_y + mount_point_offset
BODY_MASS = 43.0
MOUNT_Z = 0.14 + 0.0315      # cover_link + mount_link sobre body_link

# --- montaje de sensores (sobre body_link, que está a la altura del eje) ---
# El enunciado no fija el montaje; se usa un mástil corto para dejar la
# cámara a ~0,6 m del suelo, mirando hacia adelante con 3° hacia abajo.
ZED_FRONT = (0.30, 0.0, MOUNT_Z + 0.25, 0.0, 0.05, 0.0)
ZED_REAR = (-0.30, 0.0, MOUNT_Z + 0.25, 0.0, 0.05, 3.14159)
OUSTER = (0.0, 0.0, MOUNT_Z + 0.40, 0.0, 0.0, 0.0)

# --- ZED X (zed_macro.urdf.xacro y hoja de datos de Stereolabs) ------------
ZED_BASELINE = 0.12
ZED_HFOV = 1.92              # ~110°
ZED_MODES = {"svga": (960, 600), "hd1080": (1920, 1080), "hd1200": (1920, 1200)}


def _pose(p):
    return f"<pose>{' '.join(f'{v:.4f}' for v in p)}</pose>"


def _offset(base, dx=0.0, dy=0.0, dz=0.0):
    """Desplaza un punto en el marco del sensor (rotado solo en yaw)."""
    x, y, z, r, p, yaw = base
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * dx - s * dy, y + s * dx + c * dy, z + dz, r, p, yaw)


def camera(name, pose, topic, frame, width, height, rate, depth=False):
    kind = "depth_camera" if depth else "camera"
    fmt = "" if depth else "<format>R8G8B8</format>"
    clip = "<clip><near>0.3</near><far>20</far></clip>" if depth else "<clip><near>0.05</near><far>200</far></clip>"
    return (f"<sensor name='{name}' type='{kind}'>{_pose(pose)}<always_on>true</always_on>"
            f"<update_rate>{rate}</update_rate><topic>{topic}</topic><gz_frame_id>{frame}</gz_frame_id>"
            f"<camera><horizontal_fov>{ZED_HFOV}</horizontal_fov>"
            f"<image><width>{width}</width><height>{height}</height>{fmt}</image>{clip}</camera></sensor>")


def zed_x(prefix, pose, mode, rate, depth):
    """Visual + sensores de una ZED X. `prefix` es el nombre del nodo del wrapper (zed, zed_rear)."""
    w, h = ZED_MODES[mode]
    ns = f"/{prefix}/zed_node"
    out = [f"<visual name='{prefix}_body'>{_pose(_offset(pose, 0, 0, -0.016))}"
           "<geometry><mesh><uri>model://panther/meshes/zedx.stl</uri></mesh></geometry>"
           "<material><ambient>0.25 0.25 0.25 1</ambient><diffuse>0.25 0.25 0.25 1</diffuse></material></visual>",
           f"<visual name='{prefix}_mast'>{_pose(_offset(pose, 0, 0, -0.14))}"
           "<geometry><box><size>0.03 0.03 0.25</size></box></geometry>"
           "<material><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>"]
    out.append(camera(f"{prefix}_left", _offset(pose, -0.005, ZED_BASELINE / 2), f"{ns}/left/image_rect_color",
                      f"{prefix}_left_camera_frame_optical", w, h, rate))
    out.append(camera(f"{prefix}_right", _offset(pose, -0.005, -ZED_BASELINE / 2), f"{ns}/right/image_rect_color",
                      f"{prefix}_right_camera_frame_optical", w, h, rate))
    if depth:
        # la profundidad se calcula en la resolución más baja para no cargar el render
        out.append(camera(f"{prefix}_depth", _offset(pose, -0.005, ZED_BASELINE / 2), f"{ns}/depth/depth_registered",
                          f"{prefix}_left_camera_frame_optical", w // 2, h // 2, rate, depth=True))
    out.append(f"<sensor name='{prefix}_imu' type='imu'>{_pose(pose)}<always_on>true</always_on>"
               f"<update_rate>100</update_rate><topic>{ns}/imu/data</topic>"
               f"<gz_frame_id>{prefix}_imu_link</gz_frame_id></sensor>")
    return out


def ouster(pose):
    """Ouster OS1-32: 32 canales, 1024 x 10 Hz, FOV vertical 42,4°, alcance 0,5-90 m."""
    return [f"<visual name='ouster_body'>{_pose(pose)}"
            "<geometry><mesh><uri>model://panther/meshes/ouster_os01.dae</uri></mesh></geometry></visual>",
            f"<visual name='ouster_mast'>{_pose(_offset(pose, 0, 0, -0.2))}"
            "<geometry><box><size>0.04 0.04 0.4</size></box></geometry>"
            "<material><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>",
            f"<sensor name='ouster' type='gpu_lidar'>{_pose(_offset(pose, 0, 0, 0.036))}"
            "<always_on>true</always_on><update_rate>10</update_rate><topic>/ouster/scan</topic>"
            "<gz_frame_id>os_sensor</gz_frame_id><lidar><scan>"
            "<horizontal><samples>1024</samples><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal>"
            "<vertical><samples>32</samples><min_angle>-0.37</min_angle><max_angle>0.37</max_angle></vertical>"
            "</scan><range><min>0.5</min><max>90</max><resolution>0.005</resolution></range></lidar></sensor>",
            # IMU interna del Ouster (la que usa LIO-SAM): mismo origen que el LiDAR, extrínseca identidad
            f"<sensor name='ouster_imu' type='imu'>{_pose(_offset(pose, 0, 0, 0.036))}<always_on>true</always_on>"
            "<update_rate>100</update_rate><topic>/ouster/imu</topic><gz_frame_id>os_imu</gz_frame_id></sensor>"]


def wheel(prefix, x, y):
    mesh = f"model://panther/meshes/{prefix}_wheel.dae"
    return (f"<link name='{prefix}_wheel_link'><pose>{x} {y} 0 0 0 0</pose>"
            "<inertial><mass>3.0</mass><inertia><ixx>0.02251</ixx><iyy>0.03485</iyy><izz>0.02251</izz>"
            "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            f"<visual name='v'><geometry><mesh><uri>{mesh}</uri></mesh></geometry></visual>"
            f"<collision name='c'><pose>0 0 0 -1.5708 0 0</pose><geometry><cylinder><radius>{WHEEL_R}</radius>"
            f"<length>{WHEEL_W}</length></cylinder></geometry>"
            "<surface><friction><ode><mu>1.0</mu><mu2>0.6</mu2></ode></friction></surface></collision></link>"
            f"<joint name='{prefix}_wheel_joint' type='revolute'><parent>body_link</parent>"
            f"<child>{prefix}_wheel_link</child><axis><xyz>0 1 0</xyz>"
            "<limit><lower>-1e16</lower><upper>1e16</upper><effort>64.5</effort><velocity>10.958</velocity></limit>"
            "<dynamics><damping>0.01</damping><friction>0.1</friction></dynamics></axis></joint>")


def headlights():
    """Focos LED de trabajo sobre el mástil de cada ZED (bajo tierra son la única luz).

    Van altos y con un cono ancho para iluminar paredes y techo, como en los
    equipos mineros; montados bajos solo iluminarían el piso cercano.
    """
    out = []
    for name, base in (("front", ZED_FRONT), ("rear", ZED_REAR)):
        for side, dy in (("l", 0.18), ("r", -0.18)):
            x, y, z, _, _, yaw = _offset(base, -0.05, dy, 0.10)
            out.append(f"<light name='light_{name}_{side}' type='spot'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw}</pose>"
                       "<diffuse>0.8 0.78 0.72 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
                       "<attenuation><range>30</range><constant>1.0</constant><linear>0.12</linear>"
                       "<quadratic>0.04</quadratic></attenuation><direction>1 0 -0.03</direction>"
                       "<spot><inner_angle>1.2</inner_angle><outer_angle>2.4</outer_angle><falloff>0.8</falloff></spot>"
                       "<cast_shadows>false</cast_shadows></light>")
    return out


def panther_sdf(sensors="vpr", zed_mode="svga", cam_rate=5.0, depth=True, gnss=True, lights=False):
    """SDF del Panther. `gnss=False` bajo tierra; `lights=True` enciende los focos del robot."""
    sens = zed_x("zed", ZED_FRONT, zed_mode, cam_rate, depth)
    if gnss:
        sens.append("<sensor name='gnss' type='navsat'><always_on>true</always_on><update_rate>10</update_rate>"
                    "<topic>/fix</topic><gz_frame_id>gps_link</gz_frame_id></sensor>")
    if sensors == "full":
        sens += zed_x("zed_rear", ZED_REAR, zed_mode, cam_rate, depth=False)
        sens += ouster(OUSTER)
    if lights:
        sens += headlights()
    x, y = WHEELBASE / 2, WHEEL_Y
    wheels = "".join(wheel(p, sx * x, sy * y) for p, sx, sy in
                     (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)))
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="panther">
    <link name="body_link">
      <inertial><pose>-0.008 0.01 0.029 0 0 0</pose><mass>{BODY_MASS}</mass>
        <inertia><ixx>2.63</ixx><iyy>2.4635</iyy><izz>4.6119</izz><ixy>-0.0235</ixy><ixz>0.0523</ixz><iyz>0.0093</iyz></inertia>
      </inertial>
      <visual name="body"><geometry><mesh><uri>model://panther/meshes/base.dae</uri></mesh></geometry></visual>
      <!-- caja equivalente a base_collision.stl (más estable que la malla) -->
      <collision name="body"><pose>0 0 0.064 0 0 0</pose><geometry><box><size>0.724 0.5236 0.215</size></box></geometry></collision>
      {''.join(sens)}
    </link>
    {wheels}
    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>fl_wheel_joint</left_joint><left_joint>rl_wheel_joint</left_joint>
      <right_joint>fr_wheel_joint</right_joint><right_joint>rr_wheel_joint</right_joint>
      <wheel_separation>{2 * WHEEL_Y:.3f}</wheel_separation>
      <wheel_radius>{WHEEL_R}</wheel_radius>
      <max_linear_acceleration>1.0</max_linear_acceleration>
      <topic>/panther/cmd_vel</topic>
      <odom_topic>/panther/odometry/wheels</odom_topic>
      <frame_id>odom</frame_id><child_frame_id>base_link</child_frame_id>
    </plugin>
    <!-- pose verdadera en el marco del mundo, para evaluar la localización -->
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame>
      <odom_topic>/sim/ground_truth</odom_topic><dimensions>2</dimensions>
      <odom_publish_frequency>20</odom_publish_frequency>
    </plugin>
  </model>
</sdf>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensors", choices=["vpr", "full"], default="vpr")
    ap.add_argument("--zed-mode", choices=list(ZED_MODES), default="svga")
    ap.add_argument("--cam-rate", type=float, default=5.0)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-gnss", action="store_true")
    ap.add_argument("--lights", action="store_true")
    ap.add_argument("--out", default="panther.sdf")
    a = ap.parse_args()
    with open(a.out, "w") as f:
        f.write(panther_sdf(a.sensors, a.zed_mode, a.cam_rate, not a.no_depth, not a.no_gnss, a.lights))
    print(f"modelo escrito en {a.out}")


if __name__ == "__main__":
    main()
