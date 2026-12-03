"""Test de scripts/grabar_zed.py con un pyzed simulado (el SDK de la ZED solo existe en la Jetson)."""
import csv
import importlib.util
import os
import signal
import types
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("grabar_zed", ROOT / "scripts" / "grabar_zed.py")
grabar_zed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grabar_zed)


def fake_sl(n_frames=40, searching=3, step=0.5):
    """pyzed.sl mínimo: el robot avanza `step` m por cuadro; los primeros `searching` cuadros sin pose."""
    sl = types.SimpleNamespace()
    sl.ERROR_CODE = Enum("ERROR_CODE", "SUCCESS FAILURE")
    sl.POSITIONAL_TRACKING_STATE = Enum("STATE", "OK SEARCHING")
    sl.RESOLUTION = Enum("RESOLUTION", "HD1200 HD1080 SVGA")
    sl.UNIT = Enum("UNIT", "METER")
    sl.COORDINATE_SYSTEM = Enum("CS", "RIGHT_HANDED_Z_UP_X_FWD")
    sl.DEPTH_MODE = Enum("DEPTH_MODE", "NEURAL")            # sin NEURAL_LIGHT: usa el siguiente
    sl.SVO_COMPRESSION_MODE = Enum("SVO", "H264")
    sl.REFERENCE_FRAME = Enum("RF", "WORLD")
    sl.VIEW = Enum("VIEW", "LEFT")
    sl.TIME_REFERENCE = Enum("TR", "IMAGE")
    sl.InitParameters = sl.RuntimeParameters = sl.PositionalTrackingParameters = types.SimpleNamespace
    sl.RecordingParameters = lambda path, mode: types.SimpleNamespace(path=path, mode=mode)
    calls = {}

    class Mat:
        def __init__(self):
            self.data = None

        def get_data(self):
            return self.data

    class Translation:
        def __init__(self, v=(0, 0, 0)):
            self.v = v

        def get(self):
            return np.array(self.v, float)

    class Pose:
        def __init__(self):
            self.t = (0.0, 0.0, 0.0)

        def get_translation(self, _):
            return Translation(self.t)

    class Camera:
        def __init__(self):
            self.i = 0

        def open(self, init):
            calls["init"] = init
            return sl.ERROR_CODE.SUCCESS

        def enable_positional_tracking(self, p):
            calls["track"] = p
            return sl.ERROR_CODE.SUCCESS

        def enable_recording(self, p):
            calls["svo"] = p.path
            return sl.ERROR_CODE.SUCCESS

        def grab(self, _):
            self.i += 1
            if self.i == n_frames:
                os.kill(os.getpid(), signal.SIGINT)      # como Ctrl+C
            return sl.ERROR_CODE.SUCCESS

        def get_position(self, pose, _):
            pose.t = (step * self.i, 1.0, 0.2)
            return sl.POSITIONAL_TRACKING_STATE.SEARCHING if self.i <= searching else sl.POSITIONAL_TRACKING_STATE.OK

        def retrieve_image(self, mat, _):
            mat.data = np.zeros((12, 16, 4), np.uint8)
            mat.data[..., 0], mat.data[..., 2], mat.data[..., 3] = self.i, 200, 255     # B = i, R = 200 (BGRA)

        def get_timestamp(self, _):
            return types.SimpleNamespace(get_nanoseconds=lambda: 1000 * self.i)

        def disable_recording(self):
            calls["svo_closed"] = True

        def disable_positional_tracking(self, area=""):
            calls["area_out"] = area

        def close(self):
            calls["closed"] = True

    sl.Mat, sl.Pose, sl.Translation, sl.Camera = Mat, Pose, Translation, Camera
    return sl, calls


def args_for(tmp_path, **kw):
    a = dict(out=tmp_path / "ruta", split="db", min_dist=2.0, resolution="HD1200", fps=15,
             area_in=None, area_out=tmp_path / "ruta" / "zona.area")
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_guarda_cada_2_m_solo_con_pose_y_cierra_todo(tmp_path):
    sl, calls = fake_sl(n_frames=40, searching=3, step=0.5)
    old = signal.getsignal(signal.SIGINT)
    try:
        n = grabar_zed.record(sl, args_for(tmp_path))
    finally:
        signal.signal(signal.SIGINT, old)
    # cuadros 4..40 con pose: x = 2.0, 4.0, ..., 20.0 -> 10 imágenes (una cada 4 cuadros)
    assert n == 10
    with open(tmp_path / "ruta" / "db_poses.csv") as f:
        rows = list(csv.DictReader(f))
    assert [float(r["x"]) for r in rows] == [2.0 * k for k in range(1, 11)]
    assert {float(r["y"]) for r in rows} == {1.0}
    with open(tmp_path / "ruta" / "db_tiempos.csv") as f:
        t = list(csv.DictReader(f))
    assert [r["filename"] for r in t] == [r["filename"] for r in rows] and t[0]["t_ns"] == "4000"
    pngs = sorted((tmp_path / "ruta" / "db").glob("*.png"))
    assert len(pngs) == 10
    img = cv2.imread(str(pngs[0]))                                     # el PNG propio lo lee OpenCV
    assert img.shape == (12, 16, 3) and img[0, 0].tolist() == [4, 0, 200]   # BGR: B = cuadro 4, R = 200
    assert calls["area_out"].endswith("zona.area") and calls["closed"]
    assert calls["init"].depth_mode == sl.DEPTH_MODE.NEURAL and calls["track"].enable_area_memory


def test_falla_antes_de_crear_archivos(tmp_path):
    sl, calls = fake_sl()
    with pytest.raises(FileNotFoundError):
        grabar_zed.record(sl, args_for(tmp_path, split="query", area_in=tmp_path / "no_existe.area",
                                       area_out=None))
    assert not (tmp_path / "ruta").exists() and "init" not in calls     # se puede corregir y relanzar
    (tmp_path / "ruta" / "db").mkdir(parents=True)
    (tmp_path / "ruta" / "db" / "000000.png").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        grabar_zed.record(sl, args_for(tmp_path))                        # nunca mezcla dos recorridos
    assert "init" not in calls


def test_un_intento_sin_imagenes_no_bloquea_el_siguiente(tmp_path):
    sl, _ = fake_sl(n_frames=5, searching=10)               # nunca hay pose: no guarda nada
    old = signal.getsignal(signal.SIGINT)
    try:
        assert grabar_zed.record(sl, args_for(tmp_path)) == 0
        sl, _ = fake_sl(n_frames=12, searching=0)
        assert grabar_zed.record(sl, args_for(tmp_path)) == 3   # x = 0.5, 2.5, 4.5 -> 3 imágenes
    finally:
        signal.signal(signal.SIGINT, old)



def test_png_propio_igual_a_opencv(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    grabar_zed.write_png(tmp_path / "a.png", rgb)
    assert np.array_equal(cv2.imread(str(tmp_path / "a.png"))[:, :, ::-1], rgb)


def test_probar_guarda_una_imagen_sin_tocar_rutas(tmp_path, capsys):
    sl, calls = fake_sl(n_frames=10 ** 6)
    grabar_zed.probe(sl, args_for(tmp_path, out=tmp_path / "prueba"))
    assert (tmp_path / "prueba" / "prueba.png").exists() and calls["closed"]
    assert "cámara OK: 30/30" in capsys.readouterr().out
    assert not list((tmp_path / "prueba").glob("*.csv"))



def test_se_detiene_con_el_archivo_parar(tmp_path):
    sl, _ = fake_sl(n_frames=10 ** 6, searching=0)
    out = tmp_path / "ruta"
    out.mkdir()
    (out / "PARAR").touch()                                     # restos de una grabación anterior: se ignora
    grab = sl.Camera.grab

    def grab_y_parar(self, rt):
        if self.i == 20:
            (out / "PARAR").touch()
        return grab(self, rt)

    sl.Camera.grab = grab_y_parar
    old = signal.getsignal(signal.SIGINT)
    try:
        n = grabar_zed.record(sl, args_for(tmp_path))
    finally:
        signal.signal(signal.SIGINT, old)
    assert n == 6 and not (out / "PARAR").exists()             # cuadros 1..21: x = 0.5, 2.5, ..., 10.5
