"""Demo de localización en vivo con el Panther.

La ZED está en la Jetson del Panther. Ahí corre scripts/grabar_zed.py
--servir, que entrega por la red la imagen de la cámara en vivo y, cuando se
le pide, un cuadro en resolución completa. Otro computador conectado a la red
del robot corre este programa, ubica cada consulta con
vpr.localizer.Localizer (DINOv2 en la CPU si no hay GPU) y sirve una página
con tres estados que se repiten:

1. Cámara en vivo, con el botón para capturar la consulta.
2. Procesando, con la consulta congelada y el tiempo que lleva.
3. Resultado: la consulta junto al lugar elegido (con las líneas de los
   calces de la verificación), el recorrido 1 con ese lugar marcado y los
   candidatos en el orden de AnyLoc y después del re-ranking. El botón
   "Volver a monitorear" regresa a la cámara en vivo.

    Jetson (zed_dev)                              computador de la red del robot
    grabar_zed.py --servir ── /vista, /captura.png ──► Localizer ──► página en el puerto 8800

Para ensayar sin robot, --consultas toma las imágenes de un recorrido ya
grabado y armado con scripts/armar_ruta.py (por ejemplo un tercer recorrido).
El sistema no conoce esas imágenes, porque el mapa solo tiene las del
recorrido 1. Como traen su posición alineada al recorrido 1, además se ve la
distancia entre el lugar elegido y el real, con los mismos 5 m del Recall@1.

    python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --jetson http://<IP_JETSON>:8765
    python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --consultas ~/rutas/campus3

Se captura con el botón de la página, con la barra espaciadora o con Enter en
la terminal. Cada captura queda en --out (la consulta, la figura de
candidatos, la de calces y una fila en capturas.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

RADIUS = 5.0                       # metros, el mismo criterio de positivo que el Recall@N
WEAK_INLIERS = 15                  # el umbral tau del informe: con menos, la verificación no confirma el lugar
N_SHOW = 5                         # candidatos por fila en la página
IMG_EXT = (".png", ".jpg", ".jpeg")
CSV_COLS = ["id", "hora", "consulta", "mejor", "x", "y", "similitud", "inliers", "puesto_antes", "ms_total",
            "x_real", "y_real", "error_m", "correcto"]
LINE_BGR = (0, 215, 255)           # amarillo: se ve sobre pasto, cielo y pavimento


def decode_rgb(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("la imagen recibida no se pudo leer")
    return np.ascontiguousarray(bgr[:, :, ::-1])


def short(path: Path) -> str:
    """La ruta con ~ en vez de la carpeta personal, para el encabezado de la página."""
    try:
        return "~/" + str(Path(path).resolve().relative_to(Path.home().resolve()))
    except ValueError:
        return str(path)


def jpeg(bgr: np.ndarray, width: int | None = None, quality: int = 85) -> bytes:
    """JPEG para la página, achicado a `width` de ancho si es más grande."""
    if width and bgr.shape[1] > width:
        bgr = cv2.resize(bgr, (width, round(bgr.shape[0] * width / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# --------------------------------------------------------------------------
# Fuentes de imágenes
# --------------------------------------------------------------------------
class JetsonSource:
    """Pide un cuadro nuevo a grabar_zed.py --servir en cada captura."""

    live_ms = 120                                  # pausa de la página entre dos cuadros de la vista en vivo

    def __init__(self, url: str, timeout: float = 20.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.n = 0
        # La página carga la vista directo desde la Jetson. /vista existe desde la versión
        # del 16-dic de grabar_zed.py; con una anterior la página pasa sola a /vista.png.
        self.live = [f"{self.url}/vista", f"{self.url}/vista.png"]

    def describe(self) -> str:
        return f"cámara del Panther ({self.url})"

    def next(self) -> tuple[np.ndarray, dict]:
        try:
            with urllib.request.urlopen(f"{self.url}/captura.png", timeout=self.timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"la Jetson respondió {e.code} ({e.reason})") from e
        except OSError as e:                       # sin red, puerto cerrado o demasiado lento
            raise RuntimeError(f"no se pudo pedir la imagen a {self.url} ({e}). ¿Corre grabar_zed.py --servir "
                               "en zed_dev y este computador está en la red del Panther?") from e
        self.n += 1
        return decode_rgb(data), {"nombre": f"captura {self.n}", "real": None}


class RouteSource:
    """Imágenes de un recorrido ya grabado, al azar (un punto cualquiera de la ruta) o en orden.

    `folder` es la carpeta que deja armar_ruta.py (query/ y query_poses.csv ya
    alineadas al recorrido 1) o una carpeta con imágenes sueltas, sin posición.
    La "cámara en vivo" de la página muestra la imagen que se va a capturar.
    """

    live_ms = 800

    def __init__(self, folder: str | Path, order: str = "azar", seed: int = 0):
        folder = Path(folder).expanduser()
        self.dir = folder / "query" if (folder / "query").is_dir() else folder
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no existe la carpeta {self.dir}")
        self.names = sorted(p.name for p in self.dir.iterdir() if p.suffix.lower() in IMG_EXT)
        if not self.names:
            raise FileNotFoundError(f"no hay imágenes en {self.dir}")
        self.real: dict[str, tuple[float, float]] = {}
        poses = folder / "query_poses.csv"
        if poses.exists():
            with open(poses) as f:
                self.real = {r["filename"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(f)}
        self.aligned = (folder / "alineacion.json").exists()
        n = len(self.names)
        self.order = np.random.default_rng(seed).permutation(n) if order == "azar" else np.arange(n)
        self.i = 0
        self.live = ["/vivo.jpg"]
        self._preview: tuple[str, bytes] = ("", b"")

    def describe(self) -> str:
        pos = "con posición real" if self.real else "sin posición real"
        return f"recorrido grabado {short(self.dir)} ({len(self.names)} imágenes, {pos})"

    def _name(self) -> str:
        return self.names[self.order[self.i % len(self.names)]]

    def _read(self, name: str) -> np.ndarray:
        bgr = cv2.imread(str(self.dir / name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.dir / name)
        return bgr

    def preview(self) -> bytes:
        """JPEG de la imagen que tomará la próxima captura."""
        name = self._name()
        if self._preview[0] != name:
            self._preview = (name, jpeg(self._read(name), 1280))
        return self._preview[1]

    def next(self) -> tuple[np.ndarray, dict]:
        name = self._name()
        self.i += 1
        bgr = self._read(name)
        return np.ascontiguousarray(bgr[:, :, ::-1]), {"nombre": name, "real": self.real.get(name)}


# --------------------------------------------------------------------------
# Capturas
# --------------------------------------------------------------------------
class Demo:
    """Toma una imagen de la fuente, la ubica en el mapa y guarda el resultado. Una captura a la vez."""

    def __init__(self, loc, source, out_dir: str | Path, radius: float = RADIUS, n_show: int = N_SHOW, log=print):
        self.loc, self.source, self.radius, self.n_show, self.log = loc, source, radius, n_show, log
        self.out = Path(out_dir).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        self.results: list[dict] = []
        self.images: dict[int, dict[str, bytes]] = {}
        self.db_jpg: dict[int, bytes] = {}
        self.busy = threading.Lock()
        self.error: str | None = None
        self.pending: dict | None = None           # la captura en curso, para mostrarla mientras se procesa
        self.expected_s: float | None = None       # lo que tardó el calentamiento, para la barra de avance
        self.csv = self.out / "capturas.csv"
        if not self.csv.exists():
            self.csv.write_text(",".join(CSV_COLS) + "\n")

    def warm_up(self) -> float:
        """Ubica la primera imagen del mapa para cargar todo antes de la demo. Devuelve los segundos."""
        rgb = cv2.imread(str(self.loc.db_path(0)), cv2.IMREAD_COLOR)[:, :, ::-1]
        self.loc.localize(np.ascontiguousarray(rgb))
        t0 = time.perf_counter()
        self.loc.localize(np.ascontiguousarray(rgb))
        self.expected_s = time.perf_counter() - t0
        return self.expected_s

    def capture(self) -> dict:
        """Captura y espera el resultado."""
        with self.busy:
            try:
                return self._capture()
            finally:
                self.pending = None

    def start(self) -> bool:
        """Captura en otro hilo, para que la página siga respondiendo. False si ya hay una en curso."""
        if not self.busy.acquire(blocking=False):
            return False

        def run():
            try:
                self.error = None
                self._capture()
            except Exception as e:                 # se muestra en la página y en la terminal
                self.error = str(e)
                self.log(f"ERROR: {e}")
            finally:
                self.pending = None
                self.busy.release()

        threading.Thread(target=run, daemon=True).start()
        return True

    def _capture(self) -> dict:
        k = len(self.results) + 1
        t0 = time.perf_counter()
        self.pending = {"id": k, "t0": t0, "jpg": None}
        rgb, meta = self.source.next()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        self.pending["jpg"] = jpeg(bgr, 1280)
        ms_img = 1000 * (time.perf_counter() - t0)
        r = self.loc.localize(rgb, query_id=k)
        cands = [dict(c) for c in r.candidates]
        res = {"id": k, "hora": datetime.now().strftime("%H:%M:%S"), "consulta": meta["nombre"],
               "metodo": r.method, "verificacion": r.verifier, "mejor": cands[0], "candidatos": cands,
               "ms": {**r.ms, "imagen": round(ms_img, 1)}, "real": None}
        ok = None
        if meta.get("real") is not None:
            xr, yr = meta["real"]
            dist = [math.hypot(c["x"] - xr, c["y"] - yr) for c in cands]
            ok = [d <= self.radius for d in dist]
            for c, d, g in zip(cands, dist, ok):
                c.update(error_m=round(d, 2), correcto=g)
            res.update(real=[xr, yr], error_m=round(dist[0], 2), correcto=ok[0],
                       primer_correcto=next((i + 1 for i, g in enumerate(ok) if g), None))
        best = cands[0]
        clean, lines = self.pair_images(bgr, r)
        dbg = self.loc.debug_image(rgb, r, n_show=self.n_show, ok=ok)
        cv2.imwrite(str(self.out / f"{k:03d}_consulta.png"), bgr)
        cv2.imwrite(str(self.out / f"{k:03d}_candidatos.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(self.out / f"{k:03d}_calces.jpg"), lines, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.images[k] = {"consulta": jpeg(bgr, 1280), "par": jpeg(clean, 1600), "calces": jpeg(lines, 1600)}
        with open(self.csv, "a", newline="") as f:
            real = res["real"] or ["", ""]
            csv.writer(f).writerow([k, res["hora"], meta["nombre"], best["image"], best["x"], best["y"],
                                    best["similarity"], best["inliers"], best["rank_before"], r.ms["total"],
                                    *real, res.get("error_m", ""), res.get("correcto", "")])
        self.results.append(res)
        msg = (f"captura {k} ({meta['nombre']}): imagen {best['image']} del mapa en ({best['x']:.1f}, "
               f"{best['y']:.1f}) m, {best['inliers']} inliers, puesto {best['rank_before']} antes del "
               f"re-ranking, {r.ms['total'] / 1000:.1f} s")
        if "error_m" in res:
            msg += f", a {res['error_m']:.1f} m del lugar real ({'bien' if res['correcto'] else 'MAL'})"
        self.log(msg)
        return res

    def pair_images(self, q_bgr: np.ndarray, r, h: int = 400, gap: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """La consulta y el lugar elegido lado a lado, en color: sin líneas y con las de los calces inliers.

        Los puntos de los calces están en el tamaño con que se verificó
        (Resize del mapa), así que cada imagen se escala desde ese tamaño.
        """
        db_bgr = cv2.imread(str(self.loc.db_path(r.best["db_index"])), cv2.IMREAD_COLOR)
        if db_bgr is None:
            db_bgr = np.full_like(q_bgr, 60)
        tiles, scales = [], []
        for img in (q_bgr, db_bgr):
            tw, th = self.loc.resize.target_size(img.shape[1], img.shape[0])   # tamaño de la verificación
            w = round(tw * h / th)
            tiles.append(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))
            scales.append((w / tw, h / th))
        sep = np.full((h, gap, 3), 255, np.uint8)
        clean = np.hstack([tiles[0], sep, tiles[1]])
        lines = clean.copy()
        if r.best_matches_xy is not None:
            xy_q, xy_db = r.best_matches_xy
            (sxq, syq), (sxd, syd) = scales
            off = tiles[0].shape[1] + gap
            step = max(1, len(xy_q) // 150)
            for (x1, y1), (x2, y2) in zip(xy_q[::step], xy_db[::step]):
                p1 = (round(x1 * sxq), round(y1 * syq))
                p2 = (round(x2 * sxd) + off, round(y2 * syd))
                cv2.line(lines, p1, p2, LINE_BGR, 1, cv2.LINE_AA)
                cv2.circle(lines, p1, 3, LINE_BGR, -1, cv2.LINE_AA)
                cv2.circle(lines, p2, 3, LINE_BGR, -1, cv2.LINE_AA)
        return clean, lines

    def db_image(self, i: int) -> bytes:
        if i not in self.db_jpg:
            bgr = cv2.imread(str(self.loc.db_path(i)), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(self.loc.db_path(i))
            self.db_jpg[i] = jpeg(bgr, 640)
        return self.db_jpg[i]

    def state(self) -> dict:
        p = self.pending
        return {"ultimo": len(self.results), "ocupado": self.busy.locked(), "error": self.error,
                "pendiente": p["id"] if p else None, "con_imagen": bool(p and p["jpg"]),
                "transcurrido": round(time.perf_counter() - p["t0"], 1) if p else 0.0,
                "resumen": self.summary()}

    def summary(self) -> dict:
        """Aciertos de las capturas con posición real (solo en el ensayo con un recorrido grabado)."""
        known = [r for r in self.results if r["real"] is not None]
        return {"capturas": len(self.results), "con_posicion": len(known),
                "correctas": sum(r["correcto"] for r in known)}


# --------------------------------------------------------------------------
# Página
# --------------------------------------------------------------------------
PAGE = r"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Demo AnyLoc</title>
<style>
:root{--bg:#f3f3f0;--card:#fff;--ink:#1c1c1a;--muted:#686862;--line:#dcdcd5;--accent:#1f5fbf;
--ok:#2d8a3e;--bad:#c33131;--warn:#a86b12;--cand:#e08a1e;--real:#2a62c9;--route:#9b9b94}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;
display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:18px;padding:10px 20px;background:var(--card);border-bottom:1px solid var(--line)}
header h1{font-size:18px;margin:0;font-weight:650}header .sub{color:var(--muted);font-size:13px}
header>div{min-width:0}header .sub{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#pill{white-space:nowrap}
#pill{margin-left:auto;font-weight:600;font-size:14px;color:var(--muted)}
button{font:600 15px system-ui,sans-serif;border:0;border-radius:10px;cursor:pointer}
.primary{background:var(--ink);color:#fff;padding:12px 22px}.primary:disabled{background:#8f8f8a;cursor:wait}
.ghost{background:transparent;border:1px solid var(--line);color:var(--ink);padding:7px 14px}
#btn-volver{display:none;font-size:17px;padding:10px 24px;background:var(--accent);color:#fff;white-space:nowrap}
body[data-modo=resultado] #btn-volver{display:inline-block}
main{flex:1;min-height:0;padding:16px 20px;overflow:auto}
.muted{color:var(--muted)}.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
/* cámara en vivo y procesando */
#v-camara{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px;height:100%}
body[data-modo=resultado] #v-camara{display:none}
.cam{position:relative;background:#141414;border-radius:12px;overflow:hidden;display:flex;align-items:center;
justify-content:center;min-height:300px}
.cam img{width:100%;height:100%;object-fit:contain;display:block}
#pend{display:none}body[data-modo=procesando] #pend{display:block}body[data-modo=procesando] #vivo{display:none}
#sin-senal{position:absolute;inset:auto 0 0 0;padding:14px 18px;color:#fff;background:rgba(150,30,30,.85);font-weight:600}
#avance{display:none;position:absolute;left:0;right:0;bottom:0;padding:16px 20px 18px;color:#fff;
background:linear-gradient(transparent,rgba(0,0,0,.8))}body[data-modo=procesando] #avance{display:block}
#avance b{font-size:19px}.barra{height:6px;background:rgba(255,255,255,.25);border-radius:3px;margin-top:10px}
.barra i{display:block;height:100%;width:0;background:#fff;border-radius:3px;transition:width .4s linear}
aside{display:flex;flex-direction:column;gap:12px;min-height:0}
#btn-cap{font-size:21px;padding:26px 16px;border-radius:14px}
.hint{margin:-4px 0 0;color:var(--muted);font-size:13px;text-align:center}
#err{margin:0;color:var(--bad);font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.card h3{margin:0 0 6px;font-size:14px;font-weight:600}
#mapa-mini{width:100%;height:auto;display:block}
/* resultado */
#v-resultado{display:none;flex-direction:column;gap:12px;height:100%}body[data-modo=resultado] #v-resultado{display:flex}
.arriba{flex:1;min-height:220px;display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:14px}
.arriba .card{display:flex;flex-direction:column;min-height:0}
.parbox{flex:1;min-height:0;display:flex;flex-direction:column}
#par{width:auto;height:auto;max-width:100%;max-height:calc(100% - 30px);min-height:0;display:block;align-self:flex-start}
.caps{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px;font-size:14px}
.datos{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;margin-top:8px;font-size:14px}
#mapa{flex:1;min-height:0;width:100%;display:block}#leyenda{font-size:12.5px;margin:4px 0 0}
.filas{display:grid;grid-template-columns:150px repeat(5,minmax(0,1fr));gap:10px 12px;align-items:start}
.filas .rot{font-weight:600;font-size:14px;padding-top:4px}.filas .rot span{display:block;font-weight:400;color:var(--muted);font-size:12.5px}
.th{margin:0}.th img{width:100%;aspect-ratio:16/9;max-height:15vh;object-fit:cover;display:block;border-radius:6px;border:3px solid transparent}
.th.ok img{border-color:var(--ok)}.th.bad img{border-color:var(--bad)}
.th.final img{outline:3px solid var(--accent);outline-offset:2px}
.th figcaption{font-size:13px;margin-top:4px}.th figcaption b{font-size:15px;margin-right:6px}
#nota{grid-column:2/-1;font-size:13px;margin:-2px 0 0}
@media (max-width:900px){#v-camara,.arriba{grid-template-columns:minmax(0,1fr)}header{flex-wrap:wrap}#pill{margin-left:0}.cam{min-height:200px}#v-resultado{height:auto}.parbox{flex:none}#par{max-height:none}#mapa{flex:none}
.filas{grid-template-columns:repeat(3,minmax(0,1fr))}.filas .rot{grid-column:1/-1}#nota{grid-column:1/-1}}
</style></head><body data-modo="monitor">
<header><div><h1>Reconocimiento visual de lugares</h1><div class="sub" id="sub"></div></div>
<span id="pill">Cámara en vivo</span><button id="btn-volver">Volver a monitorear</button></header>
<main>
<section id="v-camara">
  <div class="cam" id="cam"><img id="vivo" alt="cámara en vivo"><img id="pend" alt="consulta">
    <div id="sin-senal" hidden></div>
    <div id="avance"><b id="av-titulo"></b><div id="av-texto"></div><div class="barra"><i id="av-barra"></i></div></div></div>
  <aside>
    <button id="btn-cap" class="primary">Capturar consulta</button>
    <p class="hint">o barra espaciadora</p>
    <p id="err" hidden></p>
    <div class="card"><h3>Recorrido 1, el mapa</h3><svg id="mapa-mini" viewBox="0 0 600 460"></svg>
      <div class="muted" id="ultimo" style="font-size:13px"></div><div class="muted" id="resumen" style="font-size:13px"></div></div>
    <button id="btn-ultimo" class="ghost" hidden>Ver el último resultado</button>
  </aside>
</section>
<section id="v-resultado">
  <div class="arriba">
    <div class="card"><div class="parbox"><img id="par" alt="consulta y lugar elegido">
      <div class="caps" id="caps"><div id="cap-q"></div><div id="cap-b"></div></div></div>
      <div class="datos" id="datos"></div></div>
    <div class="card"><h3>Recorrido 1, el mapa</h3><svg id="mapa" viewBox="0 0 600 460"></svg><p class="muted" id="leyenda"></p></div>
  </div>
  <div class="card filas" id="filas"></div>
</section>
</main>
<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
let modo = "monitor", shown = null, actual = null, calces = false, mapa = null, ultimo = null, enviando = false;
$("sub").textContent = CFG.metodo + " con re-ranking " + CFG.verificacion + ", mapa del recorrido 1 (" + CFG.n_mapa + " imágenes)";
$("sub").title = CFG.fuente;

function setModo(m) {
  modo = m; document.body.dataset.modo = m;
  $("pill").textContent = m === "monitor" ? "Cámara en vivo" : m === "procesando" ? "Procesando" : "Resultado de la consulta " + actual.id;
  $("btn-cap").disabled = m === "procesando";
  $("btn-cap").textContent = m === "procesando" ? "Procesando..." : "Capturar consulta";
}

// ---- cámara en vivo: se pide el cuadro siguiente recién cuando llegó el anterior
let vi = 0, fallas = 0;
function cuadro() {
  if (modo !== "monitor" || document.hidden) { setTimeout(cuadro, 300); return; }
  const url = CFG.vivo[vi], img = new Image();
  img.alt = "cámara en vivo";
  img.onload = () => { img.id = "vivo"; $("cam").replaceChild(img, $("vivo")); fallas = 0;
    $("sin-senal").hidden = true; setTimeout(cuadro, CFG.vivo_ms); };
  img.onerror = () => { fallas++;
    if (fallas >= 3 && vi < CFG.vivo.length - 1) { vi++; fallas = 0; }
    if (fallas >= 2 && vi === CFG.vivo.length - 1) { $("sin-senal").hidden = false;
      $("sin-senal").textContent = "Sin imagen de la cámara. Revisar que grabar_zed.py --servir esté corriendo en la Jetson."; }
    setTimeout(cuadro, 1000); };
  img.src = url + (url.includes("?") ? "&" : "?") + "t=" + Date.now();
}

// ---- captura
function capturar() {
  if (modo === "procesando" || enviando) return;
  enviando = true;
  fetch("/capturar", {method: "POST"}).then(() => { enviando = false; poll(); }).catch(() => { enviando = false; });
}
function volver() { setModo("monitor"); }
$("btn-cap").onclick = capturar; $("btn-volver").onclick = volver;
$("btn-ultimo").onclick = () => { if (ultimo) mostrar(ultimo); };
document.addEventListener("click", e => { if (e.target.tagName === "BUTTON") e.target.blur(); });
document.addEventListener("keydown", e => {
  if (e.code !== "Space" && e.code !== "Enter") return; e.preventDefault();
  if (document.activeElement) document.activeElement.blur();
  if (modo === "monitor") capturar(); else if (modo === "resultado") volver();
});

// ---- mapa
const S = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) { const n = document.createElementNS(S, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text;
  parent.appendChild(n); return n; }
function vista() {
  const xy = mapa.xy, pad = 24, W = 600, H = 460, xs = xy.map(p => p[0]), ys = xy.map(p => p[1]);
  const x0 = Math.min(...xs) - 6, x1 = Math.max(...xs) + 6, y0 = Math.min(...ys) - 6, y1 = Math.max(...ys) + 6;
  const s = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
  const ox = (W - s * (x1 - x0)) / 2, oy = (H - s * (y1 - y0)) / 2;
  return {s, W, H, pad, px: x => ox + s * (x - x0), py: y => H - oy - s * (y - y0)};   // y hacia arriba, como en ROS
}
function ruta(svg) {
  const v = vista(), xy = mapa.xy; svg.innerHTML = "";
  el("polyline", {points: xy.map(p => v.px(p[0]) + "," + v.py(p[1])).join(" "), fill: "none",
    stroke: "var(--route)", "stroke-width": 2.5}, svg);
  xy.forEach((p, i) => { const c = el("circle", {cx: v.px(p[0]), cy: v.py(p[1]), r: 2.2, fill: "var(--route)"}, svg);
    el("title", {}, c, mapa.nombres[i] + "  (" + p[0].toFixed(1) + ", " + p[1].toFixed(1) + ") m"); });
  el("text", {x: v.px(xy[0][0]) + 6, y: v.py(xy[0][1]) - 6, "font-size": 13, fill: "var(--muted)"}, svg, "inicio");
  const m10 = 10 * v.s; el("line", {x1: v.W - v.pad - m10, y1: v.H - 10, x2: v.W - v.pad, y2: v.H - 10, stroke: "var(--ink)", "stroke-width": 2}, svg);
  el("text", {x: v.W - v.pad - m10, y: v.H - 15, "font-size": 12, fill: "var(--ink)"}, svg, "10 m");
  return v;
}
function marcar(svg, r, todos) {
  const v = ruta(svg), px = v.px, py = v.py, g = el("g", {}, svg);
  const col = r.real ? (r.correcto ? "var(--ok)" : "var(--bad)") : (r.mejor.inliers < CFG.debil ? "var(--warn)" : "var(--accent)");
  if (todos) r.candidatos.slice(1).reverse().forEach(c => {
    el("circle", {cx: px(c.x), cy: py(c.y), r: 6, fill: "var(--cand)", opacity: .85}, g);
    el("text", {x: px(c.x) + 8, y: py(c.y) + 4, "font-size": 12, fill: "var(--cand)"}, g, c.rank); });
  if (r.real && todos) { const [xr, yr] = r.real;
    el("circle", {cx: px(xr), cy: py(yr), r: CFG.radio * v.s, fill: "none", stroke: "var(--real)", "stroke-dasharray": "4 3"}, g); }
  el("circle", {cx: px(r.mejor.x), cy: py(r.mejor.y), r: todos ? 12 : 10, fill: col, stroke: "#fff", "stroke-width": 3}, g);
  if (todos) el("text", {x: px(r.mejor.x) + 15, y: py(r.mejor.y) - 11, "font-size": 16, "font-weight": 700, fill: col}, g, "1");
  if (r.real && todos) { const [xr, yr] = r.real, d = `M${px(xr)-7},${py(yr)-7}L${px(xr)+7},${py(yr)+7}M${px(xr)-7},${py(yr)+7}L${px(xr)+7},${py(yr)-7}`;
    el("path", {d, stroke: "#fff", "stroke-width": 6}, g); el("path", {d, stroke: "var(--real)", "stroke-width": 3}, g); }
}

// ---- resultado
function fila(titulo, detalle, lista, texto, r) {
  const f = $("filas"), rot = document.createElement("div"); rot.className = "rot";
  rot.textContent = titulo; const sp = document.createElement("span"); sp.textContent = detalle; rot.appendChild(sp); f.appendChild(rot);
  for (let i = 0; i < CFG.n_show; i++) {
    const c = lista[i], fig = document.createElement("figure"); fig.className = "th"; f.appendChild(fig);
    if (!c) continue;
    if (c.db_index === r.mejor.db_index) fig.classList.add("final");
    if (c.correcto !== undefined) fig.classList.add(c.correcto ? "ok" : "bad");
    const img = document.createElement("img"); img.src = `/db/${c.db_index}.jpg`; img.alt = c.image; img.title = c.image;
    const cap = document.createElement("figcaption"), b = document.createElement("b");
    const [n, t] = texto(c); b.textContent = n; cap.append(b, t); fig.append(img, cap);
  }
}
function mostrar(r) {
  actual = r; ultimo = r; calces = false;
  $("par").src = `/captura/${r.id}_par.jpg`;
  $("cap-q").textContent = "Consulta" + (r.consulta.startsWith("captura") ? "" : " (" + r.consulta + ")");
  $("cap-b").textContent = "Lugar elegido: imagen " + r.mejor.image + " del recorrido 1";
  const d = $("datos"); d.innerHTML = "";
  const add = (txt, cls) => { const s = document.createElement("span"); s.textContent = txt; if (cls) s.className = cls; d.appendChild(s); return s; };
  const bt = document.createElement("button"); bt.className = "ghost"; bt.textContent = "Mostrar calces";
  bt.onclick = () => { calces = !calces; $("par").src = `/captura/${r.id}_${calces ? "calces" : "par"}.jpg`;
    bt.textContent = calces ? "Ocultar calces" : "Mostrar calces"; };
  d.appendChild(bt);
  add(r.mejor.inliers + " inliers con " + CFG.verificacion, r.mejor.inliers < CFG.debil ? "warn" : "");
  add(r.mejor.rank_before === 1 ? CFG.metodo + " ya lo tenía primero" : CFG.metodo + " lo tenía en el puesto " + r.mejor.rank_before);
  const ms = r.ms; add((ms.total / 1000).toFixed(1) + " s (" + (CFG.metodo === "AnyLoc" ? "DINOv2" : "descriptor") + " y búsqueda " + ((ms.global + ms.search) / 1000).toFixed(1) +
    " s, re-ranking " + (ms.verify / 1000).toFixed(1) + " s)", "muted");
  if (r.mejor.inliers < CFG.debil) add("Menos de " + CFG.debil + " inliers: la verificación no confirma el lugar", "warn");
  if (r.real) add("A " + r.error_m.toFixed(1) + " m del lugar real, " + (r.correcto ? "correcto" : "incorrecto"), r.correcto ? "ok" : "bad");
  marcar($("mapa"), r, true);
  $("leyenda").textContent = "Punto grande: lugar elegido. Naranjos: los demás candidatos, con su puesto después del re-ranking." +
    (r.real ? " Cruz azul: posición real de la consulta, con un círculo de " + CFG.radio + " m." : "");
  $("filas").innerHTML = "";
  const antes = [...r.candidatos].sort((a, b) => a.rank_before - b.rank_before);
  fila("Sin re-ranking", "orden de " + CFG.metodo + " por similitud", antes, c => [c.rank_before, "similitud " + c.similarity.toFixed(3)], r);
  fila("Con re-ranking", "reordenados por inliers con " + CFG.verificacion, r.candidatos,
    c => [c.rank, c.inliers + " inliers" + (c.rank_before !== c.rank ? ", antes " + c.rank_before : "")], r);
  if (r.mejor.rank_before > CFG.n_show) { const p = document.createElement("p"); p.id = "nota"; p.className = "muted";
    p.textContent = "El lugar elegido venía del puesto " + r.mejor.rank_before + " de " + CFG.metodo + ", fuera de los " + CFG.n_show + " que se muestran arriba.";
    $("filas").appendChild(p); }
  marcar($("mapa-mini"), r, false);
  $("ultimo").textContent = "Última consulta (" + r.hora + "): imagen " + r.mejor.image + ", " + r.mejor.inliers + " inliers";
  $("btn-ultimo").hidden = false;
  setModo("resultado");
  requestAnimationFrame(ajustarRotulos);
}

// los rótulos de la consulta y del lugar elegido van bajo cada mitad de la imagen, que se achica para caber en la pantalla
function ajustarRotulos() { const im = $("par"); if (im.naturalWidth) $("caps").style.width = im.clientWidth + "px"; }
$("par").onload = ajustarRotulos; window.addEventListener("resize", ajustarRotulos);

// ---- estado del servidor
let pendImg = null;
async function poll() {
  let e; try { e = await (await fetch("/estado.json")).json(); } catch { return; }
  if (shown === null) shown = e.ultimo;
  const s = e.resumen; $("resumen").textContent = s.con_posicion ? `${s.correctas} de ${s.con_posicion} consultas a menos de ${CFG.radio} m del lugar real` : "";
  $("err").hidden = e.ocupado || !e.error; if (e.error) $("err").textContent = "Error: " + e.error;
  if (e.ocupado) {
    if (modo !== "procesando") { pendImg = null; setModo("procesando"); $("pend").removeAttribute("src"); }
    if (e.con_imagen && pendImg !== e.pendiente) { pendImg = e.pendiente; $("pend").src = "/pendiente.jpg?id=" + e.pendiente; }
    $("av-titulo").textContent = "Procesando la consulta " + e.pendiente;
    $("av-texto").textContent = e.con_imagen ? e.transcurrido.toFixed(1) + " s" + (CFG.esperado ? " de unos " + CFG.esperado.toFixed(1) + " s" : "") :
      "pidiendo la imagen a la cámara...";
    $("av-barra").style.width = CFG.esperado ? Math.min(95, 100 * e.transcurrido / CFG.esperado) + "%" : "50%";
    return;
  }
  if (e.ultimo > shown) { shown = e.ultimo;
    const r = await (await fetch(`/captura/${e.ultimo}.json`)).json(); mostrar(r); return; }
  if (modo === "procesando") setModo("monitor");
}
fetch("/mapa.json").then(x => x.json()).then(m => { mapa = m; ruta($("mapa-mini")); poll(); setInterval(poll, 400); cuadro(); });
</script></body></html>"""


def make_server(demo: Demo, port: int = 8800, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    loc = demo.loc
    src = demo.source
    config = json.dumps({"fuente": src.describe(), "metodo": "AnyLoc" if loc.method == "anyloc" else loc.method,
                         "verificacion": loc.verifier.split("-")[0].replace("xfeat", "XFeat").replace("sift", "SIFT"),
                         "radio": demo.radius, "debil": WEAK_INLIERS, "n_show": demo.n_show,
                         "vivo": src.live, "vivo_ms": src.live_ms, "n_mapa": len(loc.db_names),
                         "esperado": round(demo.expected_s, 1) if demo.expected_s else None})
    page = PAGE.replace("__CONFIG__", config).encode()
    mapa = json.dumps({"xy": np.asarray(loc.db_xy).tolist(), "nombres": list(loc.db_names)}).encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code: int = 200):
            self.send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    return self.send(page, "text/html; charset=utf-8")
                if path == "/mapa.json":
                    return self.send(mapa, "application/json")
                if path == "/estado.json":
                    return self.send_json(demo.state())
                if path == "/pendiente.jpg":
                    p = demo.pending
                    if p and p["jpg"]:
                        return self.send(p["jpg"], "image/jpeg")
                    return self.send_json({"error": "no hay captura en curso"}, 404)
                if path == "/vivo.jpg" and hasattr(src, "preview"):
                    return self.send(src.preview(), "image/jpeg")
                m = re.fullmatch(r"/captura/(\d+)\.json", path)
                if m and 1 <= int(m[1]) <= len(demo.results):
                    return self.send_json(demo.results[int(m[1]) - 1])
                m = re.fullmatch(r"/captura/(\d+)_(consulta|par|calces)\.jpg", path)
                if m and int(m[1]) in demo.images:
                    return self.send(demo.images[int(m[1])][m[2]], "image/jpeg")
                m = re.fullmatch(r"/db/(\d+)\.jpg", path)
                if m and int(m[1]) < len(loc.db_names):
                    return self.send(demo.db_image(int(m[1])), "image/jpeg")
                self.send_json({"error": "no existe"}, 404)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)

        def do_POST(self):
            if self.path.split("?")[0] == "/capturar":
                return self.send_json({"empezo": demo.start()})
            self.send_json({"error": "no existe"}, 404)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def read_terminal(demo: Demo):
    """Enter en la terminal también captura."""
    for _ in sys.stdin:
        if not demo.start():
            print("todavía va la captura anterior", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo de localización: captura una imagen y la ubica en el mapa")
    ap.add_argument("--map", required=True, help="mapa de vpr.localizer build (.pt)")
    ap.add_argument("--route", help="carpeta del recorrido 1 con db/ (por defecto la guardada en el mapa)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jetson", metavar="URL", help="grabar_zed.py --servir, p. ej. http://<IP_JETSON>:8765")
    src.add_argument("--consultas", metavar="CARPETA", help="recorrido grabado para ensayar (salida de armar_ruta.py)")
    ap.add_argument("--orden", choices=("azar", "secuencial"), default="azar", help="con --consultas")
    ap.add_argument("--method", default="anyloc")
    ap.add_argument("--verifier", default="xfeat-fundamental")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--min-inliers", type=int, default=0, help="umbral del re-ranking (ver rerank.reorder)")
    ap.add_argument("--device", default="cuda", help="cuda si hay GPU; si no, la CPU")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 para abrir la página desde otro computador de la red")
    ap.add_argument("--out", help="dónde guardar las capturas (por defecto demo_capturas/<fecha>)")
    ap.add_argument("--sin-navegador", action="store_true", help="no abrir el navegador")
    a = ap.parse_args(argv)

    from .localizer import Localizer
    print("cargando el mapa y DINOv2 (la primera vez tarda) ...", flush=True)
    loc = Localizer(a.map, a.method, a.verifier, a.top_n, a.device, route_dir=a.route,
                    rerank_min_inliers=a.min_inliers)
    if not loc.db_path(0).exists():
        raise SystemExit(f"no encuentro las imágenes del mapa en {loc.route / 'db'}; "
                         "pasar --route con la carpeta del recorrido 1 (la que tiene db/)")
    source = JetsonSource(a.jetson) if a.jetson else RouteSource(a.consultas, a.orden)
    if a.consultas and source.real and not source.aligned:
        print("AVISO: la carpeta no trae alineacion.json; si las posiciones no están en el marco del recorrido 1 "
              "(armar_ruta.py), la distancia al lugar real no sirve", flush=True)
    out = a.out or f"demo_capturas/{datetime.now():%Y%m%d_%H%M%S}"
    demo = Demo(loc, source, out)
    secs = demo.warm_up()
    print(f"listo: una consulta tarda {secs:.1f} s en {loc.device} "
          f"({loc.method} + {loc.verifier}, imágenes a {loc.cfg.resize})", flush=True)
    server = make_server(demo, a.port, a.host)
    url = f"http://localhost:{server.server_address[1]}"
    otro = (f"\ndesde otro computador: http://<ip de este computador>:{server.server_address[1]}"
            if a.host == "0.0.0.0" else "")
    print(f"fuente: {source.describe()}\npágina: {url}{otro}\ncapturas en: {demo.out}\n"
          "Enter aquí también captura. Ctrl+C termina.", flush=True)
    if sys.stdin and sys.stdin.isatty():
        threading.Thread(target=read_terminal, args=(demo,), daemon=True).start()
    if not a.sin_navegador:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        s = demo.summary()
        extra = f", {s['correctas']} de {s['con_posicion']} a menos de {RADIUS:.0f} m" if s["con_posicion"] else ""
        print(f"\n{s['capturas']} capturas guardadas en {demo.out}{extra}", flush=True)


if __name__ == "__main__":
    main()
