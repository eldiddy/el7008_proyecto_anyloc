"""Tests de la demo (vpr/demo.py): capturas desde un recorrido grabado, página y conexión con la Jetson.

Usan la ruta sintética de test_parte2 con un mapa de VLAD-SIFT, así que no
necesitan DINOv2 ni GPU. La Jetson se reemplaza por la LiveView de
grabar_zed.py en modo captura, la misma clase que corre en zed_dev.
"""
import csv
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_parte2 import make_route
from vpr.demo import Demo, JetsonSource, RouteSource, make_server
from vpr.localizer import Localizer, MapConfig, build_map

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("grabar_zed", ROOT / "scripts" / "grabar_zed.py")
grabar_zed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grabar_zed)


@pytest.fixture
def demo(tmp_path):
    route = tmp_path / "ruta"
    make_route(route)                                   # 6 lugares cada 10 m, consultas a 0.5 m y rotadas 8°
    cfg = MapConfig(route=str(route), methods=["vlad-sift"], local=["sift"], sift_vlad_clusters=4,
                    max_kp=400, vocab_max_desc=5000, device="cpu", cache_dir=str(tmp_path / "cache"))
    cfg.kmeans.n_init = 1
    build_map(cfg, tmp_path / "mapa.pt", log=lambda *_: None)
    loc = Localizer(tmp_path / "mapa.pt", "vlad-sift", "sift-fundamental", top_n=4, device="cpu")
    logs = []
    d = Demo(loc, RouteSource(route, "secuencial"), tmp_path / "capturas", log=logs.append)
    d.logs = logs
    return d


def test_ubica_cada_consulta_y_guarda_todo(demo):
    for i in range(6):
        r = demo.capture()
        assert r["consulta"] == f"{i:06d}.png" and r["mejor"]["db_index"] == i
        assert r["real"] == [10.0 * i, 0.5] and r["error_m"] == 0.5 and r["correcto"]
        assert r["primer_correcto"] == 1 and set(r["ms"]) >= {"imagen", "global", "verify", "total"}
    assert demo.summary() == {"capturas": 6, "con_posicion": 6, "correctas": 6}
    assert len(list(demo.out.glob("*_consulta.png"))) == 6 and (demo.out / "006_candidatos.jpg").exists()
    with open(demo.out / "capturas.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["mejor"] for r in rows] == [f"{i:06d}.png" for i in range(6)] and rows[2]["error_m"] == "0.5"
    assert "a 0.5 m del lugar real (bien)" in demo.logs[0]


def test_al_azar_recorre_todas_sin_repetir(tmp_path):
    make_route(tmp_path / "r")
    src = RouteSource(tmp_path / "r", "azar", seed=3)
    names = [src.next()[1]["nombre"] for _ in range(6)]
    assert sorted(names) == [f"{i:06d}.png" for i in range(6)] and names != sorted(names)


def test_imagenes_sueltas_sin_posicion(tmp_path):
    (tmp_path / "fotos").mkdir()
    cv2.imwrite(str(tmp_path / "fotos" / "a.jpg"), np.zeros((20, 30, 3), np.uint8))
    rgb, meta = RouteSource(tmp_path / "fotos").next()
    assert rgb.shape == (20, 30, 3) and meta == {"nombre": "a.jpg", "real": None}


def test_pagina_captura_y_muestra_resultado(demo):
    server = make_server(demo, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    get = lambda p: urllib.request.urlopen(base + p, timeout=10).read()
    try:
        html = get("/").decode()
        assert "AnyLoc" in html and '"metodo": "vlad-sift"' in html and "__CONFIG__" not in html
        assert len(json.loads(get("/mapa.json"))["xy"]) == 6
        req = urllib.request.Request(base + "/capturar", method="POST")
        assert json.loads(urllib.request.urlopen(req, timeout=10).read())["empezo"]
        for _ in range(500):
            e = json.loads(get("/estado.json"))
            if e["ultimo"] == 1 and not e["ocupado"]:
                break
            time.sleep(0.02)
        assert e["error"] is None and e["resumen"]["correctas"] == 1
        assert json.loads(get("/captura/1.json"))["mejor"]["db_index"] == 0
        for p in ("/captura/1_candidatos.jpg", "/captura/1_consulta.jpg", "/db/3.jpg"):
            assert cv2.imdecode(np.frombuffer(get(p), np.uint8), cv2.IMREAD_COLOR) is not None
        with pytest.raises(urllib.error.HTTPError):
            get("/captura/2.json")
    finally:
        server.shutdown()
        server.server_close()


def test_error_de_la_fuente_se_informa_y_no_bloquea(demo):
    class Falla:
        live = None

        def next(self):
            raise RuntimeError("sin red")

    demo.source = Falla()
    assert demo.start()
    for _ in range(200):
        if not demo.busy.locked():
            break
        time.sleep(0.01)
    assert demo.error == "sin red" and not demo.busy.locked() and demo.results == []


def test_trae_cuadros_de_grabar_zed_servir():
    """El PNG que arma grabar_zed.py en la Jetson llega igual al notebook."""
    view = grabar_zed.LiveView(0, capture=True)
    rgb = np.random.default_rng(2).integers(0, 256, (120, 192, 3), dtype=np.uint8)
    done = threading.Event()

    def ciclo_de_la_camara():                       # lo que hace serve() después de cada grab
        while not done.is_set():
            if view.want.is_set():
                view.deliver(rgb)
            time.sleep(0.002)

    th = threading.Thread(target=ciclo_de_la_camara, daemon=True)
    th.start()
    try:
        src = JetsonSource(f"http://127.0.0.1:{view.port}")
        got, meta = src.next()
        assert np.array_equal(got, rgb) and meta == {"nombre": "captura 1", "real": None}
        assert src.live.endswith("/vista.png")
    finally:
        done.set()
        view.close()
    with pytest.raises(RuntimeError, match="grabar_zed.py --servir"):
        JetsonSource(f"http://127.0.0.1:{view.port}", timeout=1).next()    # ya no hay nadie escuchando
