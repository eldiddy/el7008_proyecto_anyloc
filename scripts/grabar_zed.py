"""Graba un recorrido con la ZED X directo con el SDK de Stereolabs, sin ROS.

Plan B para la Jetson del Panther cuando la ZED no está publicando en ROS 2.
Deja la ruta en el mismo formato que vpr_ros/map_recorder (lo escribe la
misma clase RouteWriter), así que después sirve tal cual para
`python -m vpr.localizer build/eval`:

    <out>/db/000000.png ...      una imagen izquierda cada --min-dist metros
    <out>/db_poses.csv           filename,x,y (metros, marco de la odometría de la ZED)
    <out>/db_tiempos.csv         filename,t_ns,z (hora de la imagen, para cruzar con el GNSS después)

La posición sale del seguimiento de posición de la ZED (odometría visual e
inercial). Para que los dos recorridos queden en el mismo marco:
- el primero guarda el mapa de áreas con --area-out, y
- el segundo lo carga con --area-in. La ZED se relocaliza en el marco del
  primero al reconocer el lugar y recién ahí empieza a guardar imágenes.
Conviene igual partir los dos desde el mismo punto y mirando hacia el mismo
lado. Con --svo también queda el video completo (H.264) para volver a sacar
cuadros después con otra distancia o resolución.

Uso en la Jetson (dentro de tmux, porque el ssh se puede cortar con el robot andando):
    python scripts/grabar_zed.py --out ~/rutas/campus --split db --area-out ~/rutas/campus/zona.area --svo ~/rutas/campus/db.svo2
    python scripts/grabar_zed.py --out ~/rutas/campus --split query --area-in ~/rutas/campus/zona.area --svo ~/rutas/campus/query.svo2
Se termina con Ctrl+C (o tmux send-keys -t ruta C-c). Lo grabado hasta ahí queda usable.
"""
from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2" / "vpr_ros"))
from vpr_ros.route_writer import RouteWriter  # noqa: E402

DEPTH_MODES = ("NEURAL_LIGHT", "NEURAL")   # el seguimiento de posición necesita profundidad; el primero que exista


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
        raise RuntimeError(f"no se pudo abrir la ZED: {err}")
    track = sl.PositionalTrackingParameters()
    track.enable_area_memory = True
    if args.area_in:
        track.area_file_path = str(args.area_in)
    err = cam.enable_positional_tracking(track)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"no se pudo activar el seguimiento de posición: {err}")
    if args.svo:
        Path(args.svo).parent.mkdir(parents=True, exist_ok=True)
        err = cam.enable_recording(sl.RecordingParameters(str(args.svo), sl.SVO_COMPRESSION_MODE.H264))
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"no se pudo grabar el SVO: {err}")
    return cam


def record(sl, args) -> int:
    # Todo lo que puede fallar se revisa antes de crear archivos, para poder corregir y volver a lanzar.
    if args.area_in and not Path(args.area_in).exists():
        raise FileNotFoundError(f"no existe el mapa de áreas {args.area_in}")
    split_dir = Path(args.out) / args.split
    leftovers = [Path(args.out) / f"{args.split}_{s}.csv" for s in ("poses", "tiempos")]
    if split_dir.exists() and any(split_dir.iterdir()):
        raise FileExistsError(f"{split_dir} ya tiene un recorrido; usar otra carpeta o borrarlo")
    for f in leftovers:              # un intento anterior que no guardó ninguna imagen (p. ej. sin relocalizar)
        if f.exists():
            if len(f.read_text().splitlines()) > 1:
                raise FileExistsError(f"{f} ya tiene filas; usar otra carpeta o borrarlo")
            f.unlink()
    cam = open_camera(sl, args)
    writer = RouteWriter(args.out, args.split, args.min_dist)
    times_f = open(Path(args.out) / f"{args.split}_tiempos.csv", "w", newline="")
    times = csv.writer(times_f)
    times.writerow(["filename", "t_ns", "z"])
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    image, pose, runtime = sl.Mat(), sl.Pose(), sl.RuntimeParameters()
    last_state, t_log, n_grab = None, time.time(), 0
    print(f"grabando {args.split} en {args.out} (Ctrl+C para terminar)", flush=True)
    try:
        while not stop["now"]:
            if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue
            n_grab += 1
            state = cam.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            if state != last_state:
                print(f"seguimiento: {state}", flush=True)
                last_state = state
            if state != sl.POSITIONAL_TRACKING_STATE.OK:
                continue        # sin pose confiable (o aún sin relocalizar en el mapa del primer recorrido)
            x, y, z = pose.get_translation(sl.Translation()).get()
            cam.retrieve_image(image, sl.VIEW.LEFT)
            rgb = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2RGB)
            if writer.offer(rgb, float(x), float(y)):
                t_ns = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                times.writerow([f"{writer.count - 1:06d}.png", t_ns, f"{float(z):.3f}"])
                times_f.flush()
            if time.time() - t_log > 10:
                print(f"{writer.count} imágenes, posición ({x:.1f}, {y:.1f}) m, {n_grab} cuadros leídos", flush=True)
                t_log = time.time()
    finally:
        if args.svo:
            cam.disable_recording()
        # Al desactivar el seguimiento con una ruta se guarda el mapa de áreas.
        cam.disable_positional_tracking(str(args.area_out) if args.area_out else "")
        cam.close()
        writer.close()
        times_f.close()
    print(f"listo: {writer.count} imágenes en {Path(args.out) / args.split}", flush=True)
    return writer.count


def main(argv=None):
    ap = argparse.ArgumentParser(description="Graba una ruta con la ZED X y su odometría, sin ROS")
    ap.add_argument("--out", required=True, type=Path, help="carpeta de la ruta, p. ej. ~/rutas/campus")
    ap.add_argument("--split", required=True, choices=("db", "query"))
    ap.add_argument("--min-dist", type=float, default=2.0, help="metros entre imágenes guardadas")
    ap.add_argument("--resolution", default="HD1200", help="HD1200 | HD1080 | SVGA")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--area-in", type=Path, help="mapa de áreas del primer recorrido (segundo recorrido)")
    ap.add_argument("--area-out", type=Path, help="dónde guardar el mapa de áreas (primer recorrido)")
    ap.add_argument("--svo", type=Path, help="también graba el video completo en este .svo2")
    args = ap.parse_args(argv)
    args.out = args.out.expanduser()
    for k in ("area_in", "area_out", "svo"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).expanduser())
    import pyzed.sl as sl
    record(sl, args)


if __name__ == "__main__":
    main()
