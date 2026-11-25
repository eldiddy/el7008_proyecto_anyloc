"""Conversiones sin ROS: mensajes de imagen a numpy y GNSS a metros.

Se hacen a mano y no con cv_bridge porque cv_bridge está compilado contra
el numpy y el OpenCV del sistema, y en la Jetson el entorno de Python es otro.
Las funciones solo leen los campos del mensaje (height, width, encoding,
step, data), así que se prueban sin ROS con cualquier objeto que los tenga.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# encoding -> (canales, conversión a RGB)
ENCODINGS = {
    "rgb8": (3, None),
    "bgr8": (3, cv2.COLOR_BGR2RGB),
    "rgba8": (4, cv2.COLOR_RGBA2RGB),
    "bgra8": (4, cv2.COLOR_BGRA2RGB),     # la ZED publica bgra8
    "mono8": (1, cv2.COLOR_GRAY2RGB),
}
R_EARTH = 6378137.0                       # radio ecuatorial de WGS84 (m)


def image_to_rgb(msg) -> np.ndarray:
    """sensor_msgs/Image -> RGB uint8 [H, W, 3].

    `step` es el largo de una fila en bytes y puede traer relleno al final,
    por eso se recorta cada fila a width x canales antes de dar forma.
    """
    if msg.encoding not in ENCODINGS:
        raise ValueError(f"encoding no soportado: {msg.encoding} (se aceptan {sorted(ENCODINGS)})")
    ch, conv = ENCODINGS[msg.encoding]
    buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    img = buf[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    img = img[:, :, 0] if ch == 1 else img
    return np.ascontiguousarray(img if conv is None else cv2.cvtColor(img, conv))


def compressed_to_rgb(msg) -> np.ndarray:
    """sensor_msgs/CompressedImage (jpeg o png) -> RGB uint8."""
    bgr = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"no se pudo decodificar la imagen comprimida ({msg.format})")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def bgr_fields(bgr: np.ndarray) -> dict:
    """Campos de un sensor_msgs/Image bgr8 para una imagen BGR uint8 (la imagen de depuración)."""
    h, w = bgr.shape[:2]
    return {"height": h, "width": w, "encoding": "bgr8", "is_bigendian": 0, "step": w * 3,
            "data": np.ascontiguousarray(bgr).tobytes()}


def latlon_to_xy(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Latitud y longitud -> (este, norte) en metros respecto de (lat0, lon0).

    Proyección equirectangular local: en una ruta de cientos de metros el
    error frente a una proyección UTM es de milímetros, mucho menos que el
    radio de acierto de 5 m. En la simulación, con (lat0, lon0) igual al
    origen del mundo, da las mismas coordenadas que Gazebo (marco ENU).
    """
    x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R_EARTH
    return x, y
