"""Test de scripts/armar_ruta.py con dos recorridos sintéticos de la misma ruta."""
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("armar_ruta", ROOT / "scripts" / "armar_ruta.py")
armar_ruta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(armar_ruta)


def ruta(n=250, paso=2.0):
    """Una vuelta cerrada con curvas, como la del campus, una posición cada `paso` metros."""
    s = np.arange(n) * paso
    ang = 2 * np.pi * s / s[-1]
    return np.stack([60 * np.sin(ang) + 15 * np.sin(3 * ang), 40 * (1 - np.cos(ang)) + 10 * np.sin(2 * ang)], 1)


def grabar(folder: Path, split: str, xy: np.ndarray):
    (folder / split).mkdir(parents=True)
    names = [f"{i:06d}.png" for i in range(len(xy))]
    for n in names:
        (folder / split / n).write_bytes(b"png")
    armar_ruta.write_poses(folder / f"{split}_poses.csv", names, xy)


def test_alinea_un_recorrido_girado(tmp_path):
    db = ruta()
    giro = math.radians(5.5)
    r = np.array([[math.cos(giro), -math.sin(giro)], [math.sin(giro), math.cos(giro)]])
    rng = np.random.default_rng(0)
    q_real = ruta(245, 2.03)[:-2] + rng.normal(0, 0.3, (243, 2))      # otro paso, otro ruido
    q_zed = q_real @ r.T + [0.4, -0.3]                                # partió girado y corrido
    grabar(tmp_path / "r1", "db", db)
    grabar(tmp_path / "r2", "query", q_zed)

    info = armar_ruta.build(tmp_path / "r1", tmp_path / "r2", tmp_path / "campus")

    assert abs(info["rotacion_grados"] + 5.5) < 0.3                  # deshace el giro
    assert info["antes"]["consultas_con_positivo"] < info["despues"]["consultas_con_positivo"] == 243
    assert info["despues"]["max_m"] < 2.0
    out = tmp_path / "campus"
    assert (out / "db").is_symlink() and (out / "query" / "000000.png").exists()
    with open(out / "query_poses_zed.csv") as f:                      # las originales no se tocan
        orig = np.array([[float(r["x"]), float(r["y"])] for r in csv.DictReader(f)])
    assert np.allclose(orig, q_zed, atol=1e-3)
    assert json.loads((out / "alineacion.json").read_text())["radio_m"] == 5.0


def test_no_pisa_una_ruta_existente_ni_acepta_imagenes_faltantes(tmp_path):
    grabar(tmp_path / "r1", "db", ruta(20))
    grabar(tmp_path / "r2", "query", ruta(20))
    (tmp_path / "campus").mkdir()
    (tmp_path / "campus" / "algo.txt").write_text("x")
    with pytest.raises(FileExistsError):
        armar_ruta.build(tmp_path / "r1", tmp_path / "r2", tmp_path / "campus")
    (tmp_path / "r2" / "query" / "000003.png").unlink()
    with pytest.raises(FileNotFoundError):
        armar_ruta.build(tmp_path / "r1", tmp_path / "r2", tmp_path / "otra")
    assert not (tmp_path / "otra").exists()
