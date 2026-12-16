"""Graba un recorrido con la ZED X directo con el SDK de Stereolabs, sin ROS.

Es un solo archivo que solo necesita pyzed y numpy (más la biblioteca
estándar), así que corre tal cual dentro del contenedor zed_dev de la Jetson.
Deja la ruta en el formato de vpr.data.load_route, el mismo que
vpr_ros/map_recorder, para usarla después con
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

Para no recorrer el campus grabando nada, el log dice cada 5 s cuántas
imágenes van, el estado del seguimiento y los cuadros por segundo, y avisa si
la cámara deja de entregar cuadros. Con --vista PUERTO además sirve una página
que se abre desde el navegador (por ejemplo el celular conectado a la red del
Panther) con la imagen de la cámara cada medio segundo y ese mismo estado.

Para la demo, --servir PUERTO no graba nada: deja la cámara abierta y entrega
la imagen izquierda en resolución completa a quien pida /captura.png (el
computador que corre `python -m vpr.demo --jetson http://<ip>:PUERTO`). En
/vista queda la imagen en vivo a la mitad de la resolución, renovada unas
cinco veces por segundo y en JPEG si el SDK lo permite, para que la página de
la demo se vea fluida por WiFi. Como no usa la posición, abre la cámara sin
profundidad ni seguimiento, lo más liviano para la Jetson.

Uso (dentro del contenedor):
    python3 grabar_zed.py --probar --out /tmp/prueba_zed
    python3 grabar_zed.py --out rutas/campus --split db --area-out rutas/campus/zona.area --vista 8765
    python3 grabar_zed.py --out rutas/campus --split query --area-in rutas/campus/zona.area --vista 8765
    python3 grabar_zed.py --out /tmp/demo --servir 8765
Se termina con Ctrl+C, con SIGINT o creando el archivo <out>/PARAR (sirve cuando corre
en segundo plano con docker exec -d: `docker exec zed_dev touch <out>/PARAR`).
Lo grabado hasta ahí queda usable.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import struct
import time
import json
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

VERSION = "grabar_zed 16-dic-2026"
NO_FRAMES_S = 2.0       # segundos sin cuadros antes de avisar
CAPTURE_TIMEOUT_S = 10  # espera máxima de un pedido de /captura.png
SERVE_VIEW_S = 0.2      # cada cuánto se renueva la vista en vivo en el modo --servir
AREA_TIMEOUT_S = 300    # espera máxima a que el SDK termine de escribir el mapa de áreas
DEPTH_MODES = ("NEURAL_LIGHT", "NEURAL", "PERFORMANCE")   # el seguimiento necesita profundidad; el primero que exista


def png_bytes(rgb: np.ndarray, level: int = 6) -> bytes:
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

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, level)) + chunk(b"IEND", b""))


def write_png(path: Path, rgb: np.ndarray, level: int = 6):
    Path(path).write_bytes(png_bytes(rgb, level))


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


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="1">
<title>ZED</title><style>body{{font-family:sans-serif;margin:8px;background:#111;color:#eee}}
img{{width:100%;max-width:960px}}b{{font-size:1.4em;color:{color}}}</style></head>
<body><b>{headline}</b><br>{detail}<br><img src="/vista.png?{t}"></body></html>"""


class LiveView:
    """Página con la última imagen de la cámara y el estado de la grabación (solo biblioteca estándar).

    Con capture=True también responde /captura.png con un cuadro nuevo en
    resolución completa. El pedido llega en un hilo del servidor, pero solo el
    ciclo principal toca la cámara: el hilo levanta `want`, el ciclo ve la
    marca después del siguiente grab, deja el PNG con deliver() y el hilo lo
    devuelve. Así el SDK nunca se usa desde dos hilos a la vez.
    """

    def __init__(self, port: int, capture: bool = False):
        self.lock = threading.Lock()
        self.png, self.kind = b"", "image/png"
        self.status = {"titular": "abriendo la cámara", "color": "orange", "detalle": ""}
        self.capture = capture
        self.capture_lock = threading.Lock()      # una captura a la vez
        self.want, self.got = threading.Event(), threading.Event()
        self.capture_png = b""
        self.capture_timeout = CAPTURE_TIMEOUT_S
        view = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with view.lock:
                    png, kind_view, st = view.png, view.kind, dict(view.status)
                if self.path.startswith("/captura.png") and view.capture:
                    body, kind = view.request_capture(), "image/png"
                    if body is None:
                        self.send_error(503, "la cámara no entregó un cuadro a tiempo")
                        return
                elif self.path.startswith("/vista"):          # /vista y /vista.png, el mismo cuadro
                    body, kind = png, kind_view
                elif self.path.startswith("/estado"):
                    body, kind = json.dumps(st).encode(), "application/json"
                else:
                    body = PAGE.format(color=st["color"], headline=st["titular"], detail=st["detalle"],
                                       t=time.time()).encode()
                    kind = "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):           # sin una línea por cada pedido en el log
                pass

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        except OSError as e:
            raise SystemExit(f"el puerto {port} está ocupado ({e}). ¿Hay otra grabación corriendo? "
                             "Revisar con: ps aux | grep [g]rabar_zed") from e
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def request_capture(self) -> bytes | None:
        """Pide un cuadro nuevo al ciclo principal y espera el PNG (None si no llega a tiempo)."""
        with self.capture_lock:
            self.got.clear()
            self.want.set()
            ok = self.got.wait(self.capture_timeout)
            self.want.clear()
            return self.capture_png if ok else None

    def deliver(self, rgb: np.ndarray):
        """Lo llama el ciclo principal cuando `want` está levantada: entrega el cuadro completo."""
        self.capture_png = png_bytes(rgb, level=1)
        self.want.clear()
        self.got.set()

    def update(self, rgb: np.ndarray | None = None, **status):
        # 1920x1200 -> 480x300 y compresión rápida, fuera del candado
        png = png_bytes(np.ascontiguousarray(rgb[::4, ::4]), level=1) if rgb is not None else None
        with self.lock:
            if png is not None:
                self.png, self.kind = png, "image/png"
            self.status.update(status)

    def set_view(self, body: bytes, kind: str, **status):
        """Cuadro ya codificado (JPEG o PNG) para /vista, más el estado."""
        with self.lock:
            self.png, self.kind = body, kind
            self.status.update(status)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ViewFrames:
    """Cuadros de /vista en el modo --servir.

    Le pide al SDK la imagen izquierda ya achicada a la mitad y la escribe como
    JPEG con Mat.write en memoria compartida, unas diez veces más liviana que
    el PNG. Si algo de eso falla, avisa una vez y sigue como --vista: la imagen
    completa con un píxel de cada cuatro, en PNG.
    """

    def __init__(self, sl, cam):
        self.sl, self.mat, self.res = sl, sl.Mat(), None
        shm = Path("/dev/shm")
        self.tmp = (shm if shm.is_dir() else Path("/tmp")) / f"vista_{os.getpid()}.jpg"
        try:
            r = cam.get_camera_information().camera_configuration.resolution
            self.res = sl.Resolution(r.width // 2, r.height // 2)
        except Exception as e:
            self._fallback(f"no se pudo leer la resolución ({e})")

    def _fallback(self, why: str):
        print(f"AVISO: la vista en vivo sigue en PNG ({why})", flush=True)
        self.res = None

    def frame(self, cam, image) -> tuple[bytes, str]:
        sl = self.sl
        if self.res is not None:
            try:
                err = cam.retrieve_image(self.mat, sl.VIEW.LEFT, sl.MEM.CPU, self.res)
                if err == sl.ERROR_CODE.SUCCESS:
                    err = self.mat.write(str(self.tmp))
                if err == sl.ERROR_CODE.SUCCESS:
                    return self.tmp.read_bytes(), "image/jpeg"
                self._fallback(f"el SDK respondió {err}")
            except Exception as e:
                self._fallback(str(e))
        cam.retrieve_image(image, sl.VIEW.LEFT)
        rgb = bgra_to_rgb(image.get_data())
        return png_bytes(np.ascontiguousarray(rgb[::4, ::4]), level=1), "image/png"

    def close(self):
        self.mat.free(self.sl.MEM.CPU)
        if self.tmp.exists():
            self.tmp.unlink()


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


def open_camera(sl, args, tracking: bool = True):
    """Abre la ZED. Sin seguimiento (modo --servir) tampoco calcula profundidad."""
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    init.coordinate_units = sl.UNIT.METER
    # Igual que ROS: x adelante, y a la izquierda, z arriba. Así (x, y) es el plano del suelo.
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    if tracking:
        init.depth_mode = next(getattr(sl.DEPTH_MODE, m) for m in DEPTH_MODES if hasattr(sl.DEPTH_MODE, m))
    else:
        init.depth_mode = sl.DEPTH_MODE.NONE
    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"no se pudo abrir la ZED: {err} (¿otro proceso la tiene tomada?)")
    if not tracking:
        return cam
    track = sl.PositionalTrackingParameters()
    track.enable_area_memory = True
    if args.area_in:
        track.area_file_path = str(args.area_in)
    err = cam.enable_positional_tracking(track)
    if err != sl.ERROR_CODE.SUCCESS:
        cam.close()
        raise RuntimeError(f"no se pudo activar el seguimiento de posición: {err}")
    return cam


def save_area(sl, cam, path, timeout=AREA_TIMEOUT_S) -> bool:
    """Guarda el mapa de áreas y espera a que termine antes de cerrar la cámara.

    El SDK lo escribe en segundo plano (save_area_map es asíncrono), así que se
    consulta get_area_export_state hasta que deja de estar RUNNING, como en el
    ejemplo de la documentación de Stereolabs.
    """
    print(f"guardando el mapa de áreas en {path} ...", flush=True)
    if cam.save_area_map(str(path)) != sl.ERROR_CODE.SUCCESS:
        print("AVISO: el SDK no aceptó guardar el mapa de áreas", flush=True)
        return False
    t0 = time.monotonic()
    state = cam.get_area_export_state()
    while state == sl.AREA_EXPORTING_STATE.RUNNING and time.monotonic() - t0 < timeout:
        time.sleep(0.1)
        state = cam.get_area_export_state()
    ok = state == sl.AREA_EXPORTING_STATE.SUCCESS
    print(f"mapa de áreas: {state}" + ("" if ok else " (AVISO: puede estar incompleto)"), flush=True)
    return ok


def close_camera(sl, cam, image, tracking: bool = True):
    if tracking:
        cam.disable_positional_tracking()
    image.free(sl.MEM.CPU)
    cam.close()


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
        print(f"{VERSION}: cámara OK: {ok}/30 cuadros, imagen {rgb.shape[1]}x{rgb.shape[0]}, seguimiento {state}, "
              f"guardada en {Path(args.out) / 'prueba.png'}", flush=True)
    finally:
        close_camera(sl, cam, image)


def record(sl, args) -> int:
    check_outputs(args)
    stop_file = Path(args.out) / "PARAR"
    if stop_file.exists():
        stop_file.unlink()                     # de una grabación anterior
    # La vista va primero: si el puerto está ocupado falla antes de tomar la cámara o crear archivos.
    view = LiveView(args.vista) if args.vista else None
    try:
        cam = open_camera(sl, args)
    except Exception:
        if view:
            view.close()
        raise
    writer = RouteWriter(Path(args.out), args.split, args.min_dist)
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    if view:
        print(f"vista en vivo en el puerto {view.port} (http://<ip de la jetson>:{view.port})", flush=True)
    image, pose, runtime = sl.Mat(), sl.Pose(), sl.RuntimeParameters()
    last_state, n_grab, n_window = None, 0, 0
    t_log = t_view = t_ok = time.time()
    t_saved, warned = None, False
    x, y = None, None
    print(f"{VERSION}: grabando {args.split} en {args.out} (Ctrl+C o touch {stop_file} para terminar)", flush=True)
    try:
        while not stop["now"] and not stop_file.exists():
            now = time.time()
            if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                if now - t_ok > NO_FRAMES_S and not warned:
                    print(f"AVISO: la cámara no entrega cuadros hace {now - t_ok:.0f} s", flush=True)
                    warned = True
                    if view:
                        view.update(titular="SIN CUADROS DE LA CÁMARA", color="red")
                time.sleep(0.01)
                continue
            if warned:
                print("la cámara volvió a entregar cuadros", flush=True)
                warned = False
            t_ok = now
            n_grab += 1
            n_window += 1
            state = cam.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            if state != last_state:
                print(f"seguimiento: {state}", flush=True)
                last_state = state
            tracking = state == sl.POSITIONAL_TRACKING_STATE.OK
            rgb = None
            if tracking:
                x, y, z = (float(v) for v in pose.get_translation(sl.Translation()).get())
                if writer.far_enough(x, y):
                    cam.retrieve_image(image, sl.VIEW.LEFT)
                    rgb = bgra_to_rgb(image.get_data())
                    t_ns = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                    writer.save(rgb, x, y, z, t_ns)
                    t_saved = now
            # si no hay pose (o aún sin relocalizar en el mapa del primer recorrido) no se guarda nada
            if now - t_log >= 5:
                fps = n_window / (now - t_log)
                pos = f"({x:.1f}, {y:.1f}) m" if x is not None else "sin posición"
                print(f"{writer.count} imágenes, {pos}, {fps:.1f} cuadros/s, seguimiento {state}", flush=True)
                t_log, n_window = now, 0
            if view and now - t_view >= 0.5:
                if rgb is None:
                    cam.retrieve_image(image, sl.VIEW.LEFT)
                    rgb = bgra_to_rgb(image.get_data())
                ago = f"última hace {now - t_saved:.0f} s" if t_saved else "ninguna todavía"
                pos = f"posición ({x:.1f}, {y:.1f}) m" if x is not None else "sin posición"
                view.update(rgb, titular=("GRABANDO" if tracking else f"SIN POSICIÓN: {state}"),
                            color=("lime" if tracking else "orange"),
                            detalle=f"{args.split}: {writer.count} imágenes ({ago}), {pos}")
                t_view = now
    finally:
        # Primero las imágenes y los CSV: si el SDK falla al cerrarse, la ruta ya está completa en el disco.
        writer.close()
        print(f"{writer.count} imágenes guardadas en {Path(args.out) / args.split}; cerrando la cámara", flush=True)
        if view:
            view.close()
        if stop_file.exists():
            stop_file.unlink()
        if args.area_out:
            save_area(sl, cam, args.area_out)
        close_camera(sl, cam, image)
    print("listo: cámara cerrada", flush=True)
    return writer.count


def serve(sl, args) -> int:
    """Modo demo: cámara abierta y un cuadro completo en /captura.png cada vez que lo piden.

    No guarda nada en el disco. Termina con Ctrl+C, SIGINT o <out>/PARAR.
    Devuelve cuántas capturas entregó.
    """
    stop_file = Path(args.out) / "PARAR"
    Path(args.out).mkdir(parents=True, exist_ok=True)       # para poder hacer touch <out>/PARAR
    if stop_file.exists():
        stop_file.unlink()
    view = LiveView(args.servir, capture=True)
    try:
        cam = open_camera(sl, args, tracking=False)
    except Exception:
        view.close()
        raise
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    image, runtime = sl.Mat(), sl.RuntimeParameters()
    frames = ViewFrames(sl, cam)
    n_caps, n_window, warned = 0, 0, False
    t_log = t_view = t_ok = time.time()
    fps = 0.0
    print(f"{VERSION}: demo, capturas en http://<ip de la jetson>:{view.port}/captura.png "
          f"(Ctrl+C o touch {stop_file} para terminar)", flush=True)
    try:
        while not stop["now"] and not stop_file.exists():
            now = time.time()
            if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                if now - t_ok > NO_FRAMES_S and not warned:
                    print(f"AVISO: la cámara no entrega cuadros hace {now - t_ok:.0f} s", flush=True)
                    warned = True
                    view.update(titular="SIN CUADROS DE LA CÁMARA", color="red")
                time.sleep(0.01)
                continue
            if warned:
                print("la cámara volvió a entregar cuadros", flush=True)
                warned = False
            t_ok = now
            n_window += 1
            rgb = None
            if view.want.is_set():
                cam.retrieve_image(image, sl.VIEW.LEFT)
                rgb = bgra_to_rgb(image.get_data())
                view.deliver(rgb)
                n_caps += 1
                print(f"captura {n_caps} entregada ({rgb.shape[1]}x{rgb.shape[0]})", flush=True)
            if now - t_log >= 5:
                fps = n_window / (now - t_log)
                t_log, n_window = now, 0
            if now - t_view >= SERVE_VIEW_S:
                body, kind = frames.frame(cam, image)
                view.set_view(body, kind, titular="DEMO: LISTA PARA CAPTURAR", color="lime",
                              detalle=f"{n_caps} capturas entregadas, {fps:.1f} cuadros/s")
                t_view = now
    finally:
        view.close()
        frames.close()
        if stop_file.exists():
            stop_file.unlink()
        close_camera(sl, cam, image, tracking=False)
    print(f"listo: {n_caps} capturas entregadas, cámara cerrada", flush=True)
    return n_caps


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
    ap.add_argument("--vista", type=int, default=0, metavar="PUERTO",
                    help="sirve una página con la imagen en vivo en este puerto (0 = no)")
    ap.add_argument("--servir", type=int, default=0, metavar="PUERTO",
                    help="demo: no graba, entrega cuadros completos en /captura.png en este puerto")
    args = ap.parse_args(argv)
    if sum([bool(args.split), args.probar, bool(args.servir)]) != 1:
        ap.error("elegir una sola cosa: --split db, --split query, --probar o --servir PUERTO")
    for k in ("out", "area_in", "area_out"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).expanduser())
    import pyzed.sl as sl
    if args.probar:
        probe(sl, args)
    elif args.servir:
        serve(sl, args)
    else:
        record(sl, args)


if __name__ == "__main__":
    main()
