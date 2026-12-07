"""Demo de localización en vivo, con el cálculo en el notebook.

La ZED está en la Jetson del Panther, donde no se puede instalar torch. Ahí
corre scripts/grabar_zed.py --servir, que entrega la imagen de la cámara por
la red. El notebook, conectado a la red del Panther, pide una imagen cada vez
que se captura, la ubica con vpr.localizer.Localizer (DINOv2 en la CPU si no
hay GPU) y muestra en el navegador:
- la consulta y los primeros candidatos, con sus inliers,
- las líneas de los calces con el mejor candidato (la verificación geométrica),
- el recorrido 1 (el mapa) con el lugar elegido marcado.

    Jetson (zed_dev)                         notebook
    grabar_zed.py --servir ── /captura.png ──► Localizer ──► página en localhost:8800

Para ensayar sin robot, --consultas toma las imágenes de un recorrido ya
grabado y armado con scripts/armar_ruta.py (por ejemplo un tercer recorrido).
El sistema no conoce esas imágenes, porque el mapa solo tiene las del
recorrido 1. Como traen su posición alineada al recorrido 1, además se ve la
distancia entre el lugar elegido y el real, con los mismos 5 m del Recall@1.

    python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --jetson http://<IP_JETSON>:8765
    python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --consultas ~/rutas/campus3

Se captura con el botón de la página, con la barra espaciadora o con Enter en
la terminal. Cada captura queda en --out (la imagen, la figura de candidatos
y una fila en capturas.csv), para el informe.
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
IMG_EXT = (".png", ".jpg", ".jpeg")
CSV_COLS = ["id", "hora", "consulta", "mejor", "x", "y", "similitud", "inliers", "ms_total",
            "x_real", "y_real", "error_m", "correcto"]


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

    def __init__(self, url: str, timeout: float = 20.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.n = 0
        self.live = f"{self.url}/vista.png"        # la página muestra la cámara en vivo desde aquí

    def describe(self) -> str:
        return f"cámara de la Jetson ({self.url})"

    def next(self) -> tuple[np.ndarray, dict]:
        try:
            with urllib.request.urlopen(f"{self.url}/captura.png", timeout=self.timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"la Jetson respondió {e.code} ({e.reason})") from e
        except OSError as e:                       # sin red, puerto cerrado o demasiado lento
            raise RuntimeError(f"no se pudo pedir la imagen a {self.url} ({e}). ¿Corre grabar_zed.py --servir "
                               "en zed_dev y el notebook está en la red del Panther?") from e
        self.n += 1
        return decode_rgb(data), {"nombre": f"captura {self.n}", "real": None}


class RouteSource:
    """Imágenes de un recorrido ya grabado, al azar (un punto cualquiera de la ruta) o en orden.

    `folder` es la carpeta que deja armar_ruta.py (query/ y query_poses.csv ya
    alineadas al recorrido 1) o una carpeta con imágenes sueltas, sin posición.
    """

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
        self.live = None

    def describe(self) -> str:
        pos = "con posición real" if self.real else "sin posición real"
        return f"recorrido pregrabado {short(self.dir)} ({len(self.names)} imágenes, {pos})"

    def next(self) -> tuple[np.ndarray, dict]:
        name = self.names[self.order[self.i % len(self.names)]]
        self.i += 1
        bgr = cv2.imread(str(self.dir / name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.dir / name)
        return np.ascontiguousarray(bgr[:, :, ::-1]), {"nombre": name, "real": self.real.get(name)}


# --------------------------------------------------------------------------
# Capturas
# --------------------------------------------------------------------------
class Demo:
    """Toma una imagen de la fuente, la ubica en el mapa y guarda el resultado. Una captura a la vez."""

    def __init__(self, loc, source, out_dir: str | Path, radius: float = RADIUS, n_show: int = 5, log=print):
        self.loc, self.source, self.radius, self.n_show, self.log = loc, source, radius, n_show, log
        self.out = Path(out_dir).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        self.results: list[dict] = []
        self.images: dict[int, dict[str, bytes]] = {}
        self.db_jpg: dict[int, bytes] = {}
        self.busy = threading.Lock()
        self.error: str | None = None
        self.csv = self.out / "capturas.csv"
        if not self.csv.exists():
            self.csv.write_text(",".join(CSV_COLS) + "\n")

    def warm_up(self) -> float:
        """Ubica la primera imagen del mapa para cargar todo antes de la demo. Devuelve los segundos."""
        rgb = cv2.imread(str(self.loc.db_path(0)), cv2.IMREAD_COLOR)[:, :, ::-1]
        self.loc.localize(np.ascontiguousarray(rgb))
        t0 = time.perf_counter()
        self.loc.localize(np.ascontiguousarray(rgb))
        return time.perf_counter() - t0

    def capture(self) -> dict:
        """Captura y espera el resultado (la usan los tests y start)."""
        with self.busy:
            return self._capture()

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
                self.busy.release()

        threading.Thread(target=run, daemon=True).start()
        return True

    def _capture(self) -> dict:
        k = len(self.results) + 1
        t0 = time.perf_counter()
        rgb, meta = self.source.next()
        ms_img = 1000 * (time.perf_counter() - t0)
        r = self.loc.localize(rgb, query_id=k)
        best = r.best
        res = {"id": k, "hora": datetime.now().strftime("%H:%M:%S"), "consulta": meta["nombre"],
               "metodo": r.method, "verificacion": r.verifier, "mejor": best, "candidatos": r.candidates,
               "ms": {**r.ms, "imagen": round(ms_img, 1)}, "real": None}
        ok = None
        if meta.get("real") is not None:
            xr, yr = meta["real"]
            dist = [math.hypot(c["x"] - xr, c["y"] - yr) for c in r.candidates]
            ok = [d <= self.radius for d in dist]
            res.update(real=[xr, yr], error_m=round(dist[0], 2), correcto=ok[0],
                       primer_correcto=next((i + 1 for i, g in enumerate(ok) if g), None))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        dbg = self.loc.debug_image(rgb, r, n_show=self.n_show, ok=ok)
        cv2.imwrite(str(self.out / f"{k:03d}_consulta.png"), bgr)
        cv2.imwrite(str(self.out / f"{k:03d}_candidatos.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.images[k] = {"consulta": jpeg(bgr, 960), "candidatos": jpeg(dbg, 1800)}
        with open(self.csv, "a", newline="") as f:
            real = res["real"] or ["", ""]
            csv.writer(f).writerow([k, res["hora"], meta["nombre"], best["image"], best["x"], best["y"],
                                    best["similarity"], best["inliers"], r.ms["total"], *real,
                                    res.get("error_m", ""), res.get("correcto", "")])
        self.results.append(res)
        msg = (f"captura {k} ({meta['nombre']}): imagen {best['image']} del mapa en ({best['x']:.1f}, "
               f"{best['y']:.1f}) m, {best['inliers']} inliers, {r.ms['total'] / 1000:.1f} s")
        if "error_m" in res:
            msg += f", a {res['error_m']:.1f} m del lugar real ({'bien' if res['correcto'] else 'MAL'})"
        self.log(msg)
        return res

    def db_image(self, i: int) -> bytes:
        if i not in self.db_jpg:
            bgr = cv2.imread(str(self.loc.db_path(i)), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(self.loc.db_path(i))
            self.db_jpg[i] = jpeg(bgr, 960)
        return self.db_jpg[i]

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
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#dcdcd6;--ok:#2e8b3d;--bad:#c62f2f;
--cand:#e08a1e;--real:#2a62c9;--route:#9a9a93}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,sans-serif}
header{display:flex;gap:16px;align-items:center;flex-wrap:wrap;padding:12px 16px;background:var(--card);
border-bottom:1px solid var(--line)}h1{font-size:19px;margin:0}.muted{color:var(--muted)}
button{font:600 17px system-ui;padding:10px 22px;border:0;border-radius:8px;background:#1d1d1b;color:#fff;cursor:pointer}
button:disabled{background:#999;cursor:wait}#estado{font-weight:600}#estado.err{color:var(--bad)}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px;padding:14px 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.card h2{font-size:14px;margin:0 0 8px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.pair.tres{grid-template-columns:repeat(3,minmax(0,1fr))}
.pair img{width:100%;border-radius:6px;background:#ddd;aspect-ratio:16/10;object-fit:cover}figure{margin:0}
.full{grid-column:1/-1}#cands{width:100%;border-radius:6px}.scroll{overflow-x:auto}
#datos{display:flex;gap:22px;flex-wrap:wrap;margin-top:8px}#datos b{display:block;font-size:20px}
#mapa{width:100%;height:auto;display:block}.ok{color:var(--ok)}.bad{color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:4px 6px;border-bottom:1px solid var(--line);
text-align:left}tr.sel{background:#eef3ea}tbody tr{cursor:pointer}
@media (max-width:900px){main{grid-template-columns:minmax(0,1fr)}}
</style></head><body>
<header><h1>AnyLoc en el campus</h1><span class="muted" id="fuente"></span>
<button id="btn">Capturar</button><span class="muted">barra espaciadora o Enter en la terminal</span>
<span id="estado">listo</span></header>
<main>
<section class="card"><h2 id="t-img">Consulta y lugar reconocido</h2>
<div class="pair" id="pair"><figure id="vivo-fig" hidden><img id="vivo" alt=""><figcaption class="muted">cámara en vivo</figcaption></figure>
<figure><img id="q" alt=""><figcaption class="muted" id="q-cap">consulta</figcaption></figure>
<figure><img id="b" alt=""><figcaption class="muted" id="b-cap">mejor candidato del mapa</figcaption></figure></div>
<div id="datos"></div></section>
<section class="card"><h2>Recorrido 1 (el mapa)</h2><svg id="mapa" viewBox="0 0 600 460"></svg>
<div class="muted" id="leyenda"></div></section>
<section class="card full"><h2>Candidatos y verificación geométrica</h2><img id="cands" alt=""></section>
<section class="card full"><h2>Capturas <span id="resumen" class="muted"></span></h2><div class="scroll"><table><thead><tr><th>#</th><th>hora</th>
<th>consulta</th><th>mapa</th><th>inliers</th><th>s</th><th>error</th></tr></thead><tbody id="hist"></tbody></table></div></section>
</main>
<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
let mapa = null, shown = 0, view = null;
$("fuente").textContent = CFG.fuente + " | " + CFG.metodo + " + " + CFG.verificacion;
if (CFG.vivo) { $("vivo-fig").hidden = false; $("pair").classList.add("tres");
  setInterval(() => { if (!document.hidden) $("vivo").src = CFG.vivo + "?t=" + Date.now(); }, 700); }

function capturar() { fetch("/capturar", {method: "POST"}).then(poll); }
$("btn").onclick = capturar;
document.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); capturar(); } });

const S = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) { const n = document.createElementNS(S, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text;
  parent.appendChild(n); return n; }

function setupMap() {
  const xy = mapa.xy, pad = 24, W = 600, H = 460;
  const xs = xy.map(p => p[0]), ys = xy.map(p => p[1]);
  const x0 = Math.min(...xs) - 6, x1 = Math.max(...xs) + 6, y0 = Math.min(...ys) - 6, y1 = Math.max(...ys) + 6;
  const s = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
  const ox = (W - s * (x1 - x0)) / 2, oy = (H - s * (y1 - y0)) / 2;
  view = {s, px: x => ox + s * (x - x0), py: y => H - oy - s * (y - y0)};   // y hacia arriba, como en ROS
  const svg = $("mapa"); svg.innerHTML = "";
  el("polyline", {points: xy.map(p => view.px(p[0]) + "," + view.py(p[1])).join(" "), fill: "none",
    stroke: "var(--route)", "stroke-width": 2}, svg);
  xy.forEach((p, i) => { const c = el("circle", {cx: view.px(p[0]), cy: view.py(p[1]), r: 2.2, fill: "var(--route)"}, svg);
    el("title", {}, c, mapa.nombres[i] + "  (" + p[0].toFixed(1) + ", " + p[1].toFixed(1) + ") m"); });
  el("text", {x: view.px(xy[0][0]) + 6, y: view.py(xy[0][1]) - 6, "font-size": 12, fill: "var(--muted)"}, svg, "inicio");
  const m10 = 10 * s; el("line", {x1: W - pad - m10, y1: H - 10, x2: W - pad, y2: H - 10, stroke: "var(--ink)", "stroke-width": 2}, svg);
  el("text", {x: W - pad - m10, y: H - 14, "font-size": 11, fill: "var(--ink)"}, svg, "10 m");
  el("g", {id: "capa"}, svg);
}

function drawResult(r) {
  const g = $("capa"); g.innerHTML = ""; const px = view.px, py = view.py;
  const good = r.real ? r.correcto : null;
  r.candidatos.slice(1).reverse().forEach(c => {
    el("circle", {cx: px(c.x), cy: py(c.y), r: 6, fill: "var(--cand)", opacity: .85}, g);
    el("text", {x: px(c.x) + 7, y: py(c.y) + 4, "font-size": 10, fill: "var(--cand)"}, g, c.rank); });
  if (r.real) { const [xr, yr] = r.real;
    el("circle", {cx: px(xr), cy: py(yr), r: CFG.radio * view.s, fill: "none", stroke: "var(--real)", "stroke-dasharray": "4 3"}, g);
    el("line", {x1: px(xr), y1: py(yr), x2: px(r.mejor.x), y2: py(r.mejor.y), stroke: "var(--real)", "stroke-dasharray": "2 3"}, g); }
  const col = good === false ? "var(--bad)" : "var(--ok)";
  el("circle", {cx: px(r.mejor.x), cy: py(r.mejor.y), r: 11, fill: col, stroke: "#fff", "stroke-width": 3}, g);
  el("text", {x: px(r.mejor.x) + 14, y: py(r.mejor.y) - 10, "font-size": 14, "font-weight": 700, fill: col}, g, "#1");
  if (r.real) { const [xr, yr] = r.real, d = `M${px(xr)-7},${py(yr)-7}L${px(xr)+7},${py(yr)+7}M${px(xr)-7},${py(yr)+7}L${px(xr)+7},${py(yr)-7}`;
    el("path", {d, stroke: "#fff", "stroke-width": 6}, g); el("path", {d, stroke: "var(--real)", "stroke-width": 3}, g); }
  $("leyenda").innerHTML = "Punto grande: lugar elegido. Naranjos: otros candidatos (el número es su puesto)." +
    (r.real ? " Cruz azul: posición real de la consulta, con un círculo de " + CFG.radio + " m." : "");
}

function show(r) {
  $("q").src = `/captura/${r.id}_consulta.jpg`; $("b").src = `/db/${r.mejor.db_index}.jpg`;
  $("cands").src = `/captura/${r.id}_candidatos.jpg`;
  $("q-cap").textContent = "consulta: " + r.consulta;
  $("b-cap").textContent = "mapa: " + r.mejor.image + "  (" + r.mejor.x.toFixed(1) + ", " + r.mejor.y.toFixed(1) + ") m";
  const d = [["lugar", "(" + r.mejor.x.toFixed(1) + ", " + r.mejor.y.toFixed(1) + ") m"],
    ["inliers", r.mejor.inliers], ["similitud", r.mejor.similarity.toFixed(3)],
    ["puesto antes del re-ranking", r.mejor.rank_before], ["tiempo", (r.ms.total / 1000).toFixed(1) + " s"]];
  if (r.real) d.push(["distancia al lugar real", r.error_m.toFixed(1) + " m"]);
  $("datos").innerHTML = ""; d.forEach(([k, v]) => { const s = document.createElement("span");
    s.innerHTML = "<b></b>"; s.firstChild.textContent = v; s.append(k); $("datos").appendChild(s); });
  if (r.real) { const s = $("datos").lastChild.firstChild; s.className = r.correcto ? "ok" : "bad";
    s.textContent += r.correcto ? "  correcto" : "  incorrecto"; }
  drawResult(r);
  [...$("hist").children].forEach(tr => tr.classList.toggle("sel", +tr.dataset.id === r.id));
}

function addRow(r) {
  const tr = document.createElement("tr"); tr.dataset.id = r.id;
  [r.id, r.hora, r.consulta, r.mejor.image, r.mejor.inliers, (r.ms.total / 1000).toFixed(1),
   r.real ? r.error_m.toFixed(1) + " m" : "-"].forEach(v => { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); });
  if (r.real) tr.lastChild.className = r.correcto ? "ok" : "bad";
  tr.onclick = () => fetch(`/captura/${r.id}.json`).then(x => x.json()).then(show);
  $("hist").prepend(tr);
}

async function poll() {
  const e = await (await fetch("/estado.json")).json();
  $("btn").disabled = e.ocupado;
  $("estado").className = e.error ? "err" : "";
  $("estado").textContent = e.ocupado ? "capturando y localizando..." : (e.error ? "error: " + e.error : "listo");
  const r = e.resumen; $("resumen").textContent = r.con_posicion ? `${r.correctas} de ${r.con_posicion} a menos de ${CFG.radio} m` : "";
  while (shown < e.ultimo) { shown++; const res = await (await fetch(`/captura/${shown}.json`)).json(); addRow(res);
    if (shown === e.ultimo) show(res); }
}
fetch("/mapa.json").then(x => x.json()).then(m => { mapa = m; setupMap(); poll(); setInterval(poll, 800); });
</script></body></html>"""


def make_server(demo: Demo, port: int = 8800, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    loc = demo.loc
    config = json.dumps({"fuente": demo.source.describe(), "metodo": loc.method, "verificacion": loc.verifier,
                         "radio": demo.radius, "vivo": getattr(demo.source, "live", None)})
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
                    return self.send_json({"ultimo": len(demo.results), "ocupado": demo.busy.locked(),
                                           "error": demo.error, "resumen": demo.summary()})
                m = re.fullmatch(r"/captura/(\d+)\.json", path)
                if m and 1 <= int(m[1]) <= len(demo.results):
                    return self.send_json(demo.results[int(m[1]) - 1])
                m = re.fullmatch(r"/captura/(\d+)_(consulta|candidatos)\.jpg", path)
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
    server = make_server(demo, a.port)
    url = f"http://localhost:{server.server_address[1]}"
    print(f"fuente: {source.describe()}\npágina: {url}\ncapturas en: {demo.out}\n"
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
