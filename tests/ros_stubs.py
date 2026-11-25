"""Reemplazos mínimos de rclpy y de los mensajes, para probar los nodos sin ROS.

Solo imitan lo que usan los nodos de ros2/vpr_ros: parámetros, suscripciones,
publicadores, servicios, timers, logger y reloj. Los callbacks se llaman a
mano desde el test. No reemplazan una prueba con ROS de verdad (esa está en
la guía de comandos), pero atrapan errores de lógica y de nombres antes de
llegar al robot.
"""
import sys
import types
from types import SimpleNamespace as NS

PARAMS: dict = {}        # valores que el test le da a los parámetros (como --ros-args -p)
NOW = [0.0]              # tiempo del reloj del nodo, en segundos


class _Param:
    def __init__(self, v):
        self.value = v


class _Logger:
    def __init__(self):
        self.lines = []

    def _log(self, msg, **_):
        self.lines.append(msg)

    info = warn = error = debug = _log


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)

    def get_subscription_count(self):
        return 1


class Node:
    def __init__(self, name):
        self.name, self._params, self._log = name, {}, _Logger()
        self.subs, self.pubs, self.services, self.timers = {}, {}, {}, []

    def declare_parameters(self, namespace, params):
        for n, v in params:
            self._params[n] = PARAMS.get(n, v)

    def get_parameter(self, n):
        return _Param(self._params[n])

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subs[topic] = cb

    def create_publisher(self, msg_type, topic, qos):
        self.pubs[topic] = _Pub()
        return self.pubs[topic]

    def create_service(self, srv_type, name, cb):
        self.services[name] = cb

    def create_timer(self, period, cb):
        self.timers.append((period, cb))

    def get_logger(self):
        return self._log

    def get_clock(self):
        return NS(now=lambda: NS(nanoseconds=int(NOW[0] * 1e9)))

    def destroy_node(self):
        pass


class _Msg:
    """Mensaje genérico: acepta cualquier campo por nombre."""

    def __init__(self, **kw):
        self.header = header(0.0)
        self.__dict__.update(kw)


def header(t: float):
    return NS(stamp=NS(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))), frame_id="")


class Image(_Msg):
    pass


class CompressedImage(_Msg):
    pass


class String(_Msg):
    pass


class NavSatFix(_Msg):
    pass


class Odometry(_Msg):
    pass


class PointStamped(_Msg):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.point = NS(x=0.0, y=0.0, z=0.0)


class Trigger:
    Request = NS
    Response = NS


def install():
    """Registra los módulos falsos en sys.modules (antes de importar los nodos)."""
    mods = {
        "rclpy": {"init": lambda *a, **k: None, "spin": lambda n: None, "try_shutdown": lambda: None},
        "rclpy.node": {"Node": Node},
        "rclpy.executors": {"ExternalShutdownException": type("ExternalShutdownException", (Exception,), {})},
        "rclpy.qos": {"qos_profile_sensor_data": None},
        "sensor_msgs": {}, "sensor_msgs.msg": {"Image": Image, "CompressedImage": CompressedImage,
                                               "NavSatFix": NavSatFix,
                                               "NavSatStatus": NS(STATUS_NO_FIX=-1, STATUS_FIX=0)},
        "std_msgs": {}, "std_msgs.msg": {"String": String},
        "std_srvs": {}, "std_srvs.srv": {"Trigger": Trigger},
        "geometry_msgs": {}, "geometry_msgs.msg": {"PointStamped": PointStamped},
        "nav_msgs": {}, "nav_msgs.msg": {"Odometry": Odometry},
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
