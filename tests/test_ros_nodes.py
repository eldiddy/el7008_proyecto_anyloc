"""Tests del paquete ros2/vpr_ros sin ROS.

Las conversiones y el escritor de rutas son Python puro. Los nodos se prueban
con los reemplazos de tests/ros_stubs.py: se arman con parámetros, se les
pasan mensajes a mano y se revisa lo que publican.
"""
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from PIL import Image as PILImage

import ros_stubs
from test_parte2 import make_route
from vpr.data import load_route
from vpr.localizer import MapConfig, build_map

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2" / "vpr_ros"))

from vpr_ros.conversions import bgr_fields, compressed_to_rgb, image_to_rgb, latlon_to_xy  # noqa: E402
from vpr_ros.route_writer import RouteWriter, gnss_origin  # noqa: E402


def image_msg(rgb, encoding="rgb8", pad=0, t=0.0):
    """Mensaje de imagen con el encoding pedido y `pad` bytes de relleno por fila."""
    conv = {"rgb8": None, "bgr8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_RGB2BGRA,
            "rgba8": cv2.COLOR_RGB2RGBA, "mono8": cv2.COLOR_RGB2GRAY}[encoding]
    img = rgb if conv is None else cv2.cvtColor(rgb, conv)
    h, w = img.shape[:2]
    row = img.reshape(h, -1)
    data = np.hstack([row, np.zeros((h, pad), np.uint8)]).tobytes()
    return ros_stubs.Image(height=h, width=w, encoding=encoding, step=row.shape[1] + pad, data=data,
                           header=ros_stubs.header(t))


# --------------------------------------------------------------------------
# Conversiones
# --------------------------------------------------------------------------
@pytest.mark.parametrize("enc", ["rgb8", "bgr8", "bgra8", "rgba8"])
def test_image_to_rgb_con_relleno(enc):
    rgb = np.random.default_rng(0).integers(0, 256, (7, 5, 3), dtype=np.uint8)
    assert np.array_equal(image_to_rgb(image_msg(rgb, enc, pad=3)), rgb)


def test_image_mono_y_comprimida():
    rgb = np.random.default_rng(1).integers(0, 256, (6, 4, 3), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    out = image_to_rgb(image_msg(rgb, "mono8"))
    assert out.shape == (6, 4, 3) and np.array_equal(out[:, :, 0], gray)
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert np.array_equal(compressed_to_rgb(NS(data=png.tobytes(), format="png")), rgb)
    with pytest.raises(ValueError, match="encoding"):
        image_to_rgb(NS(encoding="yuv422", height=1, width=1, step=2, data=b"00"))


def test_bgr_fields():
    bgr = np.zeros((3, 4, 3), np.uint8)
    f = bgr_fields(bgr)
    assert (f["height"], f["width"], f["step"], f["encoding"], len(f["data"])) == (3, 4, 12, "bgr8", 36)


def test_latlon_a_metros():
    lat0, lon0 = -33.4578, -70.6631
    x, y = latlon_to_xy(lat0 + 1e-4, lon0 + 1e-4, lat0, lon0)
    assert y == pytest.approx(11.13, abs=0.01)                       # 1e-4 grados de latitud ~ 11 m
    assert x == pytest.approx(11.13 * math.cos(math.radians(lat0)), abs=0.01)


# --------------------------------------------------------------------------
# Escritor de rutas
# --------------------------------------------------------------------------
def test_route_writer_cada_min_dist_y_formato(tmp_path):
    img = np.zeros((8, 8, 3), np.uint8)
    for split in ("db", "query"):
        w = RouteWriter(tmp_path, split, min_dist=2.0)
        saved = [w.offer(img, x, 0.3 if split == "query" else 0.0) for x in (0, 1, 2.5, 3, 5)]
        w.close()
        assert saved == [True, False, True, False, True]
    ds = load_route(tmp_path, "ruta")                    # lo lee el mismo cargador de los experimentos
    assert (ds.n_db, ds.n_q) == (3, 3)
    assert [len(p) for p in ds.positives] == [2, 3, 2]   # a 5 m: el primero ve 0 y 2.5, etc.
    with pytest.raises(FileExistsError):
        RouteWriter(tmp_path, "db")


def test_origen_gnss_comun(tmp_path):
    assert gnss_origin(tmp_path, -33.0, -70.0) == (-33.0, -70.0)       # primer recorrido: primera posición
    assert gnss_origin(tmp_path, -33.1, -70.1) == (-33.0, -70.0)       # segundo: el guardado
    with pytest.raises(ValueError, match="otro origen"):
        gnss_origin(tmp_path, 0, 0, -10.0, -10.0)


# --------------------------------------------------------------------------
# Nodos con ROS simulado
# --------------------------------------------------------------------------
@pytest.fixture
def ros(monkeypatch):
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in
             ("rclpy", "sensor_msgs", "std_msgs", "std_srvs", "geometry_msgs", "nav_msgs", "vpr_ros")}
    ros_stubs.install()
    for k in [k for k in sys.modules if k.startswith("vpr_ros.") and k.endswith("_node")]:
        del sys.modules[k]
    yield ros_stubs
    ros_stubs.PARAMS.clear()
    for k in [k for k in sys.modules if k.split(".")[0] in
              ("rclpy", "sensor_msgs", "std_msgs", "std_srvs", "geometry_msgs", "nav_msgs")]:
        del sys.modules[k]
    sys.modules.update(saved)


def odom(x, y, t):
    return ros_stubs.Odometry(pose=NS(pose=NS(position=NS(x=x, y=y, z=0.0))), header=ros_stubs.header(t))


def test_map_recorder_con_odometria(ros, tmp_path):
    ros.PARAMS.update(out_dir=str(tmp_path), split="db", pose_type="odom", pose_topic="/gt",
                      image_topic="/img", min_dist=2.0, max_pose_age=0.5)
    from vpr_ros.map_recorder_node import MapRecorder
    node = MapRecorder()
    img = np.full((10, 12, 3), 90, np.uint8)
    node.subs["/img"](image_msg(img, "bgra8", t=0.0))                 # sin posición todavía: no guarda
    for t, x in ((1.0, 0.0), (2.0, 1.0), (3.0, 2.5)):
        node.subs["/gt"](odom(x, 0.0, t))
        node.subs["/img"](image_msg(img, "bgra8", t=t + 0.1))
    node.subs["/img"](image_msg(img, "bgra8", t=9.0))                 # posición vieja: se descarta
    node.writer.close()
    rows = list(csv.DictReader(open(tmp_path / "db_poses.csv")))
    assert [(r["filename"], float(r["x"])) for r in rows] == [("000000.png", 0.0), ("000001.png", 2.5)]
    assert np.array_equal(cv2.imread(str(tmp_path / "db" / "000001.png"))[..., ::-1], img)


def test_map_recorder_con_gnss_y_origen_del_mundo(ros, tmp_path):
    lat0, lon0 = -33.4578, -70.6631
    ros.PARAMS.update(out_dir=str(tmp_path), split="db", pose_type="fix", pose_topic="/fix",
                      image_topic="/img", origin_lat=lat0, origin_lon=lon0)
    from vpr_ros.map_recorder_node import MapRecorder
    node = MapRecorder()
    fix = ros.NavSatFix(latitude=lat0 + 1e-4, longitude=lon0, status=NS(status=0), header=ros.header(1.0))
    node.subs["/fix"](fix)
    node.subs["/img"](image_msg(np.zeros((4, 4, 3), np.uint8), t=1.0))
    node.writer.close()
    row = next(csv.DictReader(open(tmp_path / "db_poses.csv")))
    assert (float(row["x"]), float(row["y"])) == pytest.approx((0.0, 11.13), abs=0.01)
    assert json.loads((tmp_path / "origin.json").read_text()) == {"lat0": lat0, "lon0": lon0}


def test_place_recognition_servicio_y_publicaciones(ros, tmp_path):
    route = tmp_path / "ruta"
    make_route(route)
    cfg = MapConfig(route=str(route), methods=["vlad-sift"], local=["sift"], sift_vlad_clusters=4, max_kp=400,
                    vocab_max_desc=5000, device="cpu", cache_dir=str(tmp_path / "cache"))
    cfg.kmeans.n_init = 1
    build_map(cfg, tmp_path / "mapa.pt", log=lambda *_: None)
    ros.PARAMS.update(map_file=str(tmp_path / "mapa.pt"), method="vlad-sift", verifier="sift-fundamental",
                      device="cpu", image_topic="/img", top_n=5, min_inliers=10, rate_hz=1.0)
    from vpr_ros.place_recognition_node import PlaceRecognition
    node = PlaceRecognition()
    assert "/panther/cmd_vel" not in node.pubs and not any("cmd_vel" in t for t in node.pubs)

    resp = node.services["~/localize"](NS(), NS())                   # sin imagen
    assert resp.success is False and "sin imagen" in resp.message
    q = np.asarray(PILImage.open(route / "query" / "000002.png").convert("RGB"))
    node.subs["/img"](image_msg(q, "bgra8", t=100.0))
    ros.NOW[0] = 100.5
    resp = node.services["~/localize"](NS(), NS())
    out = json.loads(resp.message)
    assert resp.success and out["best"]["db_index"] == 2 and out["stamp"] == pytest.approx(100.0)
    assert node.pubs["~/position"].msgs[-1].point.x == pytest.approx(20.0)
    assert node.pubs["~/debug_image"].msgs[-1].encoding == "bgr8"
    assert json.loads(node.pubs["~/result"].msgs[-1].data)["accepted"] is True

    period, timer = node.timers[0]
    n = len(node.pubs["~/result"].msgs)
    timer()                                                           # misma imagen: no se repite
    assert len(node.pubs["~/result"].msgs) == n
    ros.NOW[0] = 200.0
    node.subs["/img"](image_msg(q, "rgb8", t=150.0))                  # imagen de hace 50 s: no se localiza
    timer()
    assert len(node.pubs["~/result"].msgs) == n
