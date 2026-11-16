"""Utilidades compartidas por los tests.

Los tests no descargan nada: usan DINOv2 con pesos aleatorios desde un clon
local del repositorio de Meta (third_party/dinov2 o la variable DINOV2_REPO)
y datasets sintéticos con la misma estructura de carpetas que los reales.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def dinov2_repo():
    p = os.environ.get("DINOV2_REPO") or str(ROOT / "third_party" / "dinov2")
    return p if Path(p, "hubconf.py").exists() else None


needs_dinov2 = pytest.mark.skipif(dinov2_repo() is None, reason="falta el clon local de DINOv2")


@pytest.fixture
def small_vit():
    """ViT-S/14 con pesos aleatorios fijos (misma semilla en cada llamada)."""
    from vpr.backbone import load_dinov2
    torch.manual_seed(0)
    return load_dinov2("dinov2_vits14", local_repo=dinov2_repo(), pretrained=False)


def save_img(path: Path, seed: int, size=(84, 56)):
    """Imagen sintética: un patrón suave que depende de la semilla."""
    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([np.sin(xx / (5 + rng.integers(5)) + c * rng.random() * 3) * 127 + 128 for c in range(3)], -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img.astype(np.uint8)).save(path)


def make_camera_file(path: Path, xyz):
    """Archivo .camera con el centro de la cámara en la penúltima línea.

    Es la línea que lee el cargador oficial (lines[-2] de readlines). El resto
    de las líneas son de relleno: el test solo verifica que se lea esa.
    """
    lines = ["fx 0 cx", "0 fy cy", "0 0 1", "0 0 0", "1 0 0", "0 1 0", "0 0 1",
             " ".join(f"{v:.3f}" for v in xyz), "640 480"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


@pytest.fixture
def synthetic_data(tmp_path):
    """data_root con gardens/ y baidu/ sintéticos (sin 17places)."""
    root = tmp_path / "data"
    for i in range(8):
        save_img(root / "gardens/GardensPoint/day_right" / f"Image{i:03d}.jpg", i)
        save_img(root / "gardens/GardensPoint/night_right" / f"Image{i:03d}.jpg", i + 100)
        save_img(root / "gardens/GardensPoint/day_left" / f"Image{i:03d}.jpg", i + 200)
    base = root / "baidu/IDL_dataset_cvpr17_3852"
    for i in range(6):
        save_img(base / "training_images_undistort" / f"{i:06d}.jpg", 300 + i, size=(98, 70))
        make_camera_file(base / "training_gt" / f"{i:06d}.camera", (i * 5.0, 0, 1))
    for i in range(4):
        save_img(base / "query_images_undistort" / f"{i:06d}.jpg", 400 + i, size=(98, 70))
        make_camera_file(base / "query_gt" / f"{i:06d}.camera", (i * 7.0, 3, 1))
    return root
