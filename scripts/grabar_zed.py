"""Graba un recorrido con la ZED X directo con el SDK de Stereolabs, sin ROS.

Es un solo archivo que solo necesita pyzed y numpy (más la biblioteca
estándar), así que corre tal cual dentro del contenedor zed_dev de la Jetson,
sin instalar nada. Deja la ruta en el formato de vpr.data.load_route, el
mismo que vpr_ros/map_recorder, para usarla después con
`python -m vpr.localizer build/eval` en el PC del AMTC:

    <out>/db/000000.png ...      una imagen izquierda (rectificada) cada --min-dist metros
    <out>/db_poses.csv           filename,x,y en metros, en el marco de la odometría de la ZED
    <out>/db_tiempos.csv         filename,t_ns,z

AnyLoc no usa las posiciones: el mapa es solo el conjunto de imágenes y la
respuesta es la imagen del mapa más parecida. Las posiciones sirven para
saber si esa respuesta es correcta (Recall@N, positivos a menos de 5 m) y
salen del seguimiento de posición de la propia ZED (odometría visual e
inercial), sin GPS. Para que los dos recorridos queden en el mismo marco:
- el primero guarda el mapa de áreas con --area-out, y
- el segundo lo carga con --area-in. La ZED se relocaliza en el marco del
  primero al reconocer el lugar y recién ahí empieza a guardar imágenes.
Conviene igual partir los dos desde el mismo punto y mirando hacia el mismo lado.

Uso (dentro del contenedor):
    python3 grabar_zed.py --probar --out /tmp/prueba_zed
    python3 grabar_zed.py --out rutas/campus --split db --area-out rutas/campus/zona.area
    python3 grabar_zed.py --out rutas/campus --split query --area-in rutas/campus/zona.area
Se termina con Ctrl+C, con SIGINT o creando el archivo <out>/PARAR (sirve cuando corre
en segundo plano con docker exec -d: `docker exec zed_dev touch <out>/PARAR`).
Lo grabado hasta ahí queda usable.
"""
from __future__ import annotations

import argparse
import csv
import math
import signal
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DEPTH_MODES = ("NEURAL_LIGHT", "NEURAL", "PERFORMANCE")   # el seguimiento necesita profundidad; el primero que exista


def write_png(path: Path, rgb: np.ndarray, level: int = 6):
    """PNG RGB de 8 bits con solo numpy y zlib (el contenedor puede no tener OpenCV ni Pillow).

    Usa el filtro "Up" de PNG en todas las filas (cada fila menos la de arriba,
    módulo 256), que comprime bastante mejor que sin filtro en fotos.
    """
    h, w, _ = rgb.shape
    rows = rgb.reshape(h, w * 3)
    up = rows.copy()
    up[1:] -= rows[:-1]                                   # uint8: la resta da la vuelta módulo 256
    raw = np.concatenate([np.full((h, 1), 2, np.uint8), up], axis=1).tobytes()

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, level)) + chunk(b"IEND", b""))


class RouteWriter:
    """Guarda una imagen cada min_dist metros recorridos y su fila en <split>_poses.csv al momento.

    El PNG se escribe en un hilo aparte (zlib suelta el GIL), así la lectura de
    la cámara y el seguimiento de posición no se detienen mientras se comprime.
    La fila del CSV se escribe recién cuando la imagen ya está en el disco.
    """

    def __init__(self, out: Path, split: str, min_dist: float):
        self.dir = out / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.min_dist = min_dist
        self.poses_f = open(out / f"{split}_poses.csv", "w", newline="")
        self.times_f = open(out / f"{split}_tiempos.csv", "w", newline="")
        self.poses, self.times = csv.writer(self.poses_f), csv.writer(self.times_f)
        self.poses.writerow(["filename", "x", "y"])
        self.times.writerow(["filename", "t_ns", "z"])
        self.last: tuple[float, float] | None = None
        self.count = 0
        self.pool = ThreadPoolExecutor(max_workers=1)

    def far_enough(self, x: float, y: float) -> bool:
        return self.last is None or math.hypot(x - self.last[0], y - self.last[1]) >= self.min_dist

    def save(self, rgb: np.ndarray, x: float, y: float, z: float, t_ns: int):
        name = f"{self.count:06d}.png"
        self.pool.submit(self._write, name, rgb, x, y, z, t_ns)
        self.last = (x, y)
        self.count += 1

    def _write(self, name, rgb, x, y, z, t_ns):
        write_png(self.dir / name, rgb)
        self.poses.writerow([name, f"{x:.3f}", f"{y:.3f}"])
        self.times.writerow([name, t_ns, f"{z:.3f}"])
        self.poses_f.flush()
        self.times_f.flush()

    def close(self):
        self.pool.shutdown(wait=True)          # termina de escribir las imágenes pendientes
        self.poses_f.close()
        self.times_f.close()


def bgra_to_rgb(bgra: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bgra[:, :, [2, 1, 0]])


def check_outputs(args):
    """Todo lo que puede fallar se revisa antes de crear archivos, para poder corregir y volver a lanzar."""
    if args.area_in and not Path(args.area_in).exists():
        raise FileNotFoundError(f"no existe el mapa de áreas {args.area_in}")
    split_dir = Path(args.out) / args.split
    if split_dir.exists() and any(split_dir.iterdir()):
        raise FileExistsError(f"{split_dir} ya tiene un recorrido; usar otra carpeta o borrarlo")
    for s in ("poses", "tiempos"):          # un intento anterior que no guardó ninguna imagen (p. ej. sin relocalizar)
        f = Path(args.out) / f"{args.split}_{s}.csv"
        if f.exists():
            if len(f.read_text().splitlines()) > 1:
                raise FileExistsError(f"{f} ya tiene filas; usar otra carpeta o borrarlo")
            f.unlink()


def open_camera(sl, args):
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    init.coordinate_units = sl.UNIT.METER
    # Igual que ROS: x adelante, y a la izquierda, z arriba. Así (x, y) es el plano del suelo.
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init.depth_mode = next(getattr(sl.DEPTH_MODE, m) for m in DEPTH_MODES if hasattr(sl.DEPTH_MODE, m))
    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"no se pudo abrir la ZED: {err} (¿otro proceso la tiene tomada?)")
    track = sl.PositionalTrackingParameters()
    track.enable_area_memory = True
    if args.area_in:
        track.area_file_path = str(args.area_in)
    err = cam.enable_positional_tracking(track)
    if err != sl.ERROR_CODE.SUCCESS:
        cam.close()
        raise RuntimeError(f"no se pudo activar el seguimiento de posición: {err}")
    return cam


def probe(sl, args):
    """Abre la cámara, lee unos cuadros y guarda uno en <out>/prueba.png. No toca ninguna ruta."""
    cam = open_camera(sl, args)
    image, pose, runtime = sl.Mat(), sl.Pose(), sl.RuntimeParameters()
    try:
        ok = sum(cam.grab(runtime) == sl.ERROR_CODE.SUCCESS for _ in range(30))
        state = cam.get_position(pose, sl.REFERENCE_FRAME.WORLD)
        cam.retrieve_image(image, sl.VIEW.LEFT)
        rgb = bgra_to_rgb(image.get_data())
        Path(args.out).mkdir(parents=True, exist_ok=True)
        write_png(Path(args.out) / "prueba.png", rgb)
        print(f"cámara OK: {ok}/30 cuadros, imagen {rgb.shape[1]}x{rgb.shape[0]}, seguimiento {state}, "
              f"guardada en {Path(args.out) / 'prueba.png'}", flush=True)
    finally:
        cam.disable_positional_tracking("")
        cam.close()


def record(sl, args) -> int:
    check_outputs(args)
    stop_file = Path(args.out) / "PARAR"
    if stop_file.exists():
        stop_file.unlink()                     # de una grabación anterior
    cam = open_camera(sl, args)
    writer = RouteWriter(Path(args.out), args.split, args.min_dist)
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    image, pose, runtime = sl.Mat(), sl.Pose(), sl.RuntimeParameters()
    last_state, t_log, n_grab = None, time.time(), 0
    print(f"grabando {args.split} en {args.out} (Ctrl+C para terminar)", flush=True)
    try:
        while not stop["now"] and not stop_file.exists():
            if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue
            n_grab += 1
            state = cam.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            if state != last_state:
                print(f"seguimiento: {state}", flush=True)
                last_state = state
            if state != sl.POSITIONAL_TRACKING_STATE.OK:
                continue        # sin pose confiable (o aún sin relocalizar en el mapa del primer recorrido)
            x, y, z = (float(v) for v in pose.get_translation(sl.Translation()).get())
            if writer.far_enough(x, y):
                cam.retrieve_image(image, sl.VIEW.LEFT)
                t_ns = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                writer.save(bgra_to_rgb(image.get_data()), x, y, z, t_ns)
            if time.time() - t_log > 10:
                print(f"{writer.count} imágenes, posición ({x:.1f}, {y:.1f}) m, {n_grab} cuadros leídos", flush=True)
                t_log = time.time()
    finally:
        if stop_file.exists():
            stop_file.unlink()
        # Al desactivar el seguimiento con una ruta se guarda el mapa de áreas.
        cam.disable_positional_tracking(str(args.area_out) if args.area_out else "")
        cam.close()
        writer.close()
    print(f"listo: {writer.count} imágenes en {Path(args.out) / args.split}", flush=True)
    return writer.count


def main(argv=None):
    ap = argparse.ArgumentParser(description="Graba una ruta con la ZED X y su odometría, sin ROS")
    ap.add_argument("--out", required=True, type=Path, help="carpeta de la ruta, p. ej. rutas/campus")
    ap.add_argument("--split", choices=("db", "query"), help="db = recorrido 1 (mapa), query = recorrido 2")
    ap.add_argument("--probar", action="store_true", help="solo abre la cámara y guarda una imagen de prueba")
    ap.add_argument("--min-dist", type=float, default=2.0, help="metros entre imágenes guardadas")
    ap.add_argument("--resolution", default="HD1200", help="HD1200 | HD1080 | SVGA")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--area-in", type=Path, help="mapa de áreas del primer recorrido (segundo recorrido)")
    ap.add_argument("--area-out", type=Path, help="dónde guardar el mapa de áreas (primer recorrido)")
    args = ap.parse_args(argv)
    if not args.probar and not args.split:
        ap.error("falta --split db o --split query (o --probar)")
    for k in ("out", "area_in", "area_out"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).expanduser())
    import pyzed.sl as sl
    probe(sl, args) if args.probar else record(sl, args)


if __name__ == "__main__":
    main()
