"""Mundo simulado + Husarion Panther con ZED X + puente a ROS 2.

  # campus de día, con ventana de Gazebo
  ros2 launch anyloc_sim sim.launch.py world:=campus_day
  # campus de noche, sin interfaz, robot en otra posición
  ros2 launch anyloc_sim sim.launch.py world:=campus_night gui:=false x:=30 y:=0 yaw:=0
  # mina subterránea oscura y con polvo (sin GNSS, focos del robot encendidos, 2 ZED X + Ouster)
  ros2 launch anyloc_sim sim.launch.py world:=mine_dark_dust
  # recorrido automático y grabación del bag
  ros2 launch anyloc_sim sim.launch.py world:=campus_day follow:=true record:=/ruta/campus_A
  # en la mina, con odometría LiDAR dando la pose (se graba también esa pose)
  ros2 launch anyloc_sim sim.launch.py world:=mine follow:=true slam:=kiss_icp record:=/ruta/mine_A

Mundos: campus_day, campus_night (calle con edificios, GNSS disponible) y
mine, mine_dark, mine_dust, mine_dark_dust (galerías subterráneas, sin GNSS).
Se generan la primera vez en ~/.cache/anyloc_sim/<versión> (make_world.py,
make_mine.py). El modelo del Panther se genera en cada lanzamiento
(make_panther.py) según los sensores pedidos.

Por seguridad la simulación limita el descubrimiento de ROS 2 a esta
máquina (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST): el /panther/cmd_vel
simulado nunca llega a un Panther real que esté en la misma red. Gazebo usa
además su propia partición (GZ_PARTITION), así no se mezcla con otro Gazebo.
Para correr dos simulaciones a la vez en el mismo PC, cada una necesita su
propio ROS_DOMAIN_ID (si no, comparten /clock, /panther/cmd_vel, etc.).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, Shutdown)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node

from anyloc_sim import make_mine, make_world
from anyloc_sim.make_panther import panther_sdf

WORLD_VERSION = "v7"          # subirla si cambia la geometría, para regenerar la caché
CACHE = os.path.expanduser(f"~/.cache/anyloc_sim/{WORLD_VERSION}")
SHARE = get_package_share_directory("anyloc_sim")
# tamaño del circuito que recorre el seguidor en cada familia de mundos (m)
ROUTE = {"campus": (make_world.W, make_world.H), "mine": (make_mine.W, make_mine.H)}
ALIASES = {"day": "campus_day", "night": "campus_night"}


def setup(context):
    get = lambda n: LC(n).perform(context)
    world = ALIASES.get(get("world"), get("world"))
    family = "mine" if world.startswith("mine") else "campus"
    if not os.path.isfile(os.path.join(CACHE, "campus_night.sdf")):
        make_world.build(CACHE)
    if not os.path.isfile(os.path.join(CACHE, "mine_dark_dust.sdf")):
        make_mine.build(CACHE)
    world_file = os.path.join(CACHE, f"{world}.sdf")
    if not os.path.isfile(world_file):
        raise RuntimeError(f"mundo desconocido: {world}")

    # bajo tierra: sin GNSS, focos encendidos y Ouster (perfil full) para el SLAM
    sensors = get("sensors") if get("sensors") != "auto" else ("full" if family == "mine" else "vpr")
    robot = os.path.join(CACHE, "panther.sdf")
    with open(robot, "w") as f:
        f.write(panther_sdf(sensors, get("zed_mode"), float(get("cam_rate")), get("depth").lower() == "true",
                            gnss=family == "campus", lights=family == "mine"))

    # -r: arranca corriendo; -s: solo servidor; --headless-rendering: cámaras sin pantalla (EGL)
    gz = ["gz", "sim", "-r", world_file] if get("gui").lower() == "true" else \
         ["gz", "sim", "-r", "-s", "--headless-rendering", world_file]
    actions = [
        ExecuteProcess(cmd=gz, output="screen"),
        Node(package="ros_gz_sim", executable="create", output="screen",
             arguments=["-world", "anyloc_world", "-name", "panther", "-file", robot,
                        "-x", get("x"), "-y", get("y"), "-z", "0.25", "-Y", get("yaw")]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": os.path.join(SHARE, "config", "bridge.yaml"), "use_sim_time": True}]),
    ]
    if get("follow").lower() == "true":
        w, h = ROUTE[family]
        follower = Node(package="anyloc_sim", executable="route_follower", output="screen",
                        parameters=[{"width": w, "height": h, "lateral_offset": float(get("lateral_offset")),
                                     "use_sim_time": True}])
        # al terminar el recorrido se cierra todo (y el bag queda completo)
        actions += [follower, RegisterEventHandler(OnProcessExit(
            target_action=follower, on_exit=[Shutdown(reason="ruta completada")]))]
    slam = get("slam").lower()
    if slam in ("lio_sam", "both"):
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(SHARE, "launch", "slam.launch.py"))))
    if slam in ("kiss_icp", "both"):
        actions.append(Node(package="anyloc_sim", executable="lidar_odometry", output="screen",
                            parameters=[{"use_sim_time": True}]))
    if get("record"):
        # lo mismo que se grabaría en el robot real, más la pose verdadera para evaluar
        topics = ["/zed/zed_node/left/image_rect_color", "/zed/zed_node/left/camera_info", "/zed/zed_node/imu/data",
                  "/panther/odometry/wheels", "/sim/ground_truth", "/clock"]
        # la nube del Ouster no se graba (unos 10 MB/s); LIO-SAM corre en vivo y se graba su pose
        topics += ["/ouster/imu"] if sensors == "full" else []
        topics += ["/fix"] if family == "campus" else []
        topics += ["/lio_sam/mapping/odometry"] if slam in ("lio_sam", "both") else []
        topics += ["/kiss_icp/odometry"] if slam in ("kiss_icp", "both") else []
        actions.append(ExecuteProcess(cmd=["ros2", "bag", "record", "-s", "mcap", "--use-sim-time",
                                           "-o", get("record")] + topics, output="screen"))
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument("world", default_value="campus_day",
                              description="campus_day | campus_night | mine | mine_dark | mine_dust | mine_dark_dust"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("sensors", default_value="auto",
                              description="vpr: ZED X frontal (+GNSS) | full: + ZED X trasera + Ouster | auto"),
        DeclareLaunchArgument("zed_mode", default_value="svga", description="svga (960x600) | hd1080 | hd1200"),
        DeclareLaunchArgument("cam_rate", default_value="5.0", description="Hz de las cámaras simuladas"),
        DeclareLaunchArgument("depth", default_value="true", description="simular la profundidad de la ZED"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("follow", default_value="false", description="recorrer el circuito una vez"),
        DeclareLaunchArgument("lateral_offset", default_value="0.0"),
        DeclareLaunchArgument("record", default_value="", description="carpeta del bag (vacío = no grabar)"),
        DeclareLaunchArgument("slam", default_value="none",
                              description="pose sin GNSS desde el Ouster: none | kiss_icp | lio_sam | both"),
    ]
    return LaunchDescription(args + [
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.pathsep.join([CACHE, os.path.join(SHARE, "models")])),
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        SetEnvironmentVariable("GZ_PARTITION", os.environ.get("GZ_PARTITION", f"anyloc_sim_{os.getpid()}")),
        OpaqueFunction(function=setup)])
