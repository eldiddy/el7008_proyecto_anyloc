"""Escritura de una ruta en el formato de vpr.data.load_route, sin ROS.

    <out>/db/000000.png ...      imágenes del recorrido
    <out>/db_poses.csv           filename,x,y en metros
    <out>/origin.json            origen GNSS común (solo si la pose viene de /fix)

El primer recorrido se graba con split=db (será el mapa) y el segundo con
split=query (consultas para evaluar). Se guarda una imagen cada `min_dist`
metros recorridos, como los cuadros clave del paper en las rutas largas.
Cada fila del CSV se escribe y se vacía al disco en el momento, así que si
el grabador se corta lo grabado hasta ahí queda usable.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


class RouteWriter:
    def __init__(self, out_dir: str | Path, split: str = "db", min_dist: float = 2.0):
        if split not in ("db", "query"):
            raise ValueError("split debe ser db o query")
        self.out = Path(out_dir)
        self.img_dir = self.out / split
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out / f"{split}_poses.csv"
        if any(self.img_dir.iterdir()) or self.csv_path.exists():
            # Nunca se mezclan dos recorridos en la misma carpeta.
            raise FileExistsError(f"{self.img_dir} o {self.csv_path} ya existen; usar otra carpeta o borrarlos")
        self.min_dist = min_dist
        self.file = open(self.csv_path, "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["filename", "x", "y"])
        self.file.flush()
        self.last_xy: tuple[float, float] | None = None
        self.count = 0

    def offer(self, rgb: np.ndarray, x: float, y: float) -> bool:
        """Guarda la imagen si el robot avanzó al menos min_dist desde la última guardada."""
        if self.last_xy is not None and math.hypot(x - self.last_xy[0], y - self.last_xy[1]) < self.min_dist:
            return False
        name = f"{self.count:06d}.png"
        cv2.imwrite(str(self.img_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.csv.writerow([name, f"{x:.3f}", f"{y:.3f}"])
        self.file.flush()
        self.last_xy = (x, y)
        self.count += 1
        return True

    def close(self):
        self.file.close()


def gnss_origin(out_dir: str | Path, lat: float, lon: float, lat0: float = math.nan,
                lon0: float = math.nan) -> tuple[float, float]:
    """Origen común de los dos recorridos de una ruta.

    Si se pasa (lat0, lon0) se usa ese. Si no, el que guardó el primer
    recorrido en origin.json, y si es el primer recorrido, la primera
    posición recibida. Sin un origen común las posiciones de la base y de las
    consultas no serían comparables.
    """
    f = Path(out_dir) / "origin.json"
    if not (math.isnan(lat0) or math.isnan(lon0)):
        origin = (lat0, lon0)
    elif f.exists():
        d = json.loads(f.read_text())
        return d["lat0"], d["lon0"]
    else:
        origin = (lat, lon)
    if f.exists():
        d = json.loads(f.read_text())
        if abs(d["lat0"] - origin[0]) > 1e-9 or abs(d["lon0"] - origin[1]) > 1e-9:
            raise ValueError(f"{f} tiene otro origen ({d['lat0']}, {d['lon0']})")
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"lat0": origin[0], "lon0": origin[1]}))
    return origin
