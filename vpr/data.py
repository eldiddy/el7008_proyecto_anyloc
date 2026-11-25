"""Datasets de reconocimiento de lugares, ground truth y preprocesamiento.

Un dataset de VPR tiene dos conjuntos de imágenes: la base (imágenes de
referencia de lugares conocidos) y las consultas (imágenes nuevas que hay que
ubicar). El ground truth dice, para cada consulta, qué imágenes de la base
muestran el mismo lugar ("positivos").

Se replica el protocolo del paper para poder comparar con su Tabla III:
- Gardens Point Walking: base = day_right, consultas = night_right (200 y
  200). Las dos secuencias están alineadas cuadro a cuadro, así que la
  consulta i es positiva con los cuadros de la base a distancia <= 2.
- Baidu Mall: base = training_images_undistort (689), consultas =
  query_images_undistort (2292). Cada imagen trae su pose en un archivo
  .camera; los positivos son las imágenes de la base a menos de 10 m en 3D.
- 17 Places: solo se usan sus imágenes de referencia, para el vocabulario
  por dominio interior (D5-B del plan).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
import torch
from PIL import Image

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".ppm")
PATCH = 14  # tamaño de parche de DINOv2 (ViT-*/14)
ROUTE_RADIUS = 5.0  # metros; positivos en las rutas propias (simulación y campus)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------
# Estructura común
# --------------------------------------------------------------------------
@dataclass
class VPRDataset:
    """Base, consultas y positivos de un dataset.

    positives[i] es un arreglo con los índices de la base que son correctos
    para la consulta i (índices dentro de db_paths, no de la lista conjunta).
    """
    name: str
    db_paths: list[str]
    q_paths: list[str]
    positives: list[np.ndarray] = field(repr=False)

    def __post_init__(self):
        assert len(self.positives) == len(self.q_paths), "un arreglo de positivos por consulta"

    @property
    def n_db(self) -> int:
        return len(self.db_paths)

    @property
    def n_q(self) -> int:
        return len(self.q_paths)

    def summary(self) -> str:
        sin_pos = sum(len(p) == 0 for p in self.positives)
        return f"{self.name}: {self.n_db} base, {self.n_q} consultas, {sin_pos} consultas sin positivos"


def natural_key(path: str):
    """Orden natural ('img2' antes que 'img10'), para alinear secuencias por cuadro."""
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_images(folder: str | Path) -> list[str]:
    files = [str(p) for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS]
    return sorted(files, key=natural_key)


def find_dir(root: str | Path, name: str) -> Path:
    """Busca una carpeta por nombre bajo root.

    Los zips originales traen niveles de carpetas distintos según la fuente,
    así que no se asume una ruta fija.
    """
    root = Path(root)
    if (root / name).is_dir():
        return root / name
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    if not hits:
        raise FileNotFoundError(f"No encontré la carpeta '{name}' dentro de {root}")
    return hits[0]


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------
def positives_by_frame(n_q: int, n_db: int, tolerance: int) -> list[np.ndarray]:
    """Positivos para secuencias alineadas: |i - j| <= tolerance."""
    out = []
    for i in range(n_q):
        lo, hi = max(0, i - tolerance), min(n_db - 1, i + tolerance)
        out.append(np.arange(lo, hi + 1))
    return out


def positives_by_radius(db_xyz: np.ndarray, q_xyz: np.ndarray, radius: float) -> list[np.ndarray]:
    """Positivos = imágenes de la base a distancia euclidiana <= radius de la consulta.

    Con 2292 x 689 posiciones la matriz completa de distancias pesa ~12 MB,
    así que no hace falta un índice espacial.
    """
    d = np.linalg.norm(q_xyz[:, None, :] - db_xyz[None, :, :], axis=-1)  # [n_q, n_db]
    return [np.flatnonzero(row <= radius) for row in d]


# --------------------------------------------------------------------------
# Cargadores
# --------------------------------------------------------------------------
def load_gardens(root: str | Path, tolerance: int = 2) -> VPRDataset:
    """Gardens Point Walking: base de día (cámara derecha), consultas de noche (derecha)."""
    db = list_images(find_dir(root, "day_right"))
    q = list_images(find_dir(root, "night_right"))
    if len(db) != len(q):
        raise ValueError(f"Gardens: se esperaban secuencias alineadas, hay {len(db)} y {len(q)}")
    return VPRDataset("gardens", db, q, positives_by_frame(len(q), len(db), tolerance))


def read_camera_center(camera_file: str | Path) -> np.ndarray:
    """Centro de la cámara (x, y, z) desde un archivo .camera de Baidu Mall.

    El formato trae la matriz intrínseca, la rotación y al final la posición
    del centro óptico en la penúltima línea.
    """
    lines = [ln for ln in Path(camera_file).read_text().splitlines()]
    xyz = np.array(lines[-2].split(), dtype=float)
    if xyz.shape != (3,):
        raise ValueError(f"Línea de posición inesperada en {camera_file}: {lines[-2]!r}")
    return xyz


def _baidu_split(root: Path, img_dir: str, gt_dir: str) -> tuple[list[str], np.ndarray]:
    imgs = list_images(find_dir(root, img_dir))
    cams = sorted((str(p) for p in find_dir(root, gt_dir).glob("*.camera")), key=natural_key)
    by_stem = {Path(c).name.split(".")[0]: c for c in cams}
    if all(Path(p).stem in by_stem for p in imgs):
        pairs = [by_stem[Path(p).stem] for p in imgs]       # emparejado por nombre
    elif len(cams) == len(imgs):
        pairs = cams                                         # mismo orden natural en ambas carpetas
    else:
        raise ValueError(f"Baidu: {len(imgs)} imágenes y {len(cams)} archivos .camera en {gt_dir}")
    return imgs, np.stack([read_camera_center(c) for c in pairs])


def load_baidu(root: str | Path, radius: float = 10.0) -> VPRDataset:
    """Baidu Mall: base = imágenes de entrenamiento, consultas = imágenes de consulta."""
    root = Path(root)
    db, db_xyz = _baidu_split(root, "training_images_undistort", "training_gt")
    q, q_xyz = _baidu_split(root, "query_images_undistort", "query_gt")
    return VPRDataset("baidu", db, q, positives_by_radius(db_xyz, q_xyz, radius))


def load_reference_only(root: str | Path, name: str, candidates: Sequence[str]) -> list[str]:
    """Imágenes de referencia de un dataset usado solo para el vocabulario."""
    for c in candidates:
        try:
            return list_images(find_dir(root, c))
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"{name}: no encontré ninguna de {list(candidates)} en {root}")


def _read_poses(csv_file: Path) -> tuple[list[str], np.ndarray]:
    """Lee filename,x,y[,z] de un CSV de poses. Devuelve (nombres, posiciones [N, 2 o 3])."""
    import csv
    with open(csv_file) as f:
        rows = list(csv.DictReader(f))
    cols = ["x", "y"] + (["z"] if rows and "z" in rows[0] else [])
    return [r["filename"] for r in rows], np.array([[float(r[c]) for c in cols] for r in rows])


def load_route(root: str | Path, name: str, radius: float = ROUTE_RADIUS) -> VPRDataset:
    """Ruta propia: dos recorridos de la misma ruta guardados como carpetas.

    Formato (el mismo que deja el nodo map_recorder de ros2/vpr_ros):
        <root>/db/*.png         primer recorrido (la base)
        <root>/query/*.png      segundo recorrido (las consultas)
        <root>/db_poses.csv     filename,x,y[,z] en metros, un marco fijo común
        <root>/query_poses.csv
    Positivos = imágenes de la base a menos de `radius` metros.
    """
    root = Path(root)
    db_names, db_xyz = _read_poses(root / "db_poses.csv")
    q_names, q_xyz = _read_poses(root / "query_poses.csv")
    db = [str(root / "db" / n) for n in db_names]
    q = [str(root / "query" / n) for n in q_names]
    return VPRDataset(name, db, q, positives_by_radius(db_xyz, q_xyz, radius))


DATASET_DIRS = {"gardens": "gardens", "baidu": "baidu", "17places": "17places"}


def load_dataset(name: str, data_root: str | Path) -> VPRDataset:
    """Gardens, Baidu, o cualquier carpeta data_root/<name> con el formato de load_route."""
    root = Path(data_root) / DATASET_DIRS.get(name, name)
    if name == "gardens":
        return load_gardens(root)
    if name == "baidu":
        return load_baidu(root)
    if (root / "db_poses.csv").exists():
        return load_route(root, name)
    raise ValueError(f"Dataset de evaluación desconocido: {name} (no hay {root}/db_poses.csv)")


def vocabulary_images(name: str, data_root: str | Path) -> list[str]:
    """Imágenes de la base de un dataset, que son las que alimentan el k-means."""
    if name == "17places":
        return load_reference_only(Path(data_root) / DATASET_DIRS[name], name, ("ref", "reference", "Reference"))
    return load_dataset(name, data_root).db_paths


# --------------------------------------------------------------------------
# Preprocesamiento
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Resize:
    """Política de tamaño, escrita en la configuración como texto.

    - "native":   tamaño original.
    - "HxW":      tamaño fijo, p. ej. "320x320" o "480x640" (alto x ancho).
    - "short:S":  lado menor = S, manteniendo la relación de aspecto.
    Después de redimensionar siempre se recorta al centro al múltiplo de 14
    más cercano por abajo, porque DINOv2 trabaja con parches de 14 px.
    """
    spec: str = "native"

    def target_size(self, w: int, h: int) -> tuple[int, int]:
        """Devuelve (ancho, alto) antes del recorte."""
        s = self.spec.strip().lower()
        if s == "native":
            return w, h
        if s.startswith("short:"):
            side = int(s.split(":")[1])
            scale = side / min(w, h)
            return round(w * scale), round(h * scale)
        m = re.fullmatch(r"(\d+)x(\d+)", s)
        if m:
            return int(m.group(2)), int(m.group(1))  # el texto es alto x ancho
        raise ValueError(f"Política de tamaño no válida: {self.spec!r}")


def preprocess(src: str | np.ndarray, resize: Resize) -> torch.Tensor:
    """Imagen -> tensor [3, H, W] normalizado con la media y desviación de ImageNet.

    src es la ruta de un archivo o una imagen RGB uint8 [H, W, 3] ya en
    memoria (la que llega por ROS al nodo de localización). Las dos pasan por
    el mismo camino, así que una imagen guardada en PNG y la misma imagen en
    memoria dan el mismo tensor.
    Se redimensiona con interpolación bilineal de PIL y luego se recorta al
    centro a múltiplos de 14. Normalizar antes o después de redimensionar da
    lo mismo porque ambas operaciones son lineales.
    """
    img = (Image.fromarray(src) if isinstance(src, np.ndarray) else Image.open(src)).convert("RGB")
    w, h = img.size
    tw, th = resize.target_size(w, h)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.BILINEAR)
    cw, ch = (tw // PATCH) * PATCH, (th // PATCH) * PATCH
    left, top = (tw - cw) // 2, (th - ch) // 2
    img = img.crop((left, top, left + cw, top + ch))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


class _ImageList(torch.utils.data.Dataset):
    def __init__(self, paths: Sequence[str], resize: Resize):
        self.paths, self.resize = list(paths), resize

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return preprocess(self.paths[i], self.resize), i


def iter_batches(paths: Sequence[str], resize: Resize, batch_size: int,
                 num_workers: int = 2) -> Iterator[tuple[torch.Tensor, list[int]]]:
    """Recorre las imágenes en lotes del mismo tamaño, conservando el orden.

    Con "native" las imágenes pueden tener tamaños distintos y no se pueden
    apilar. Por eso se leen de a una y se agrupan solo las consecutivas que
    comparten tamaño.
    """
    loader = torch.utils.data.DataLoader(_ImageList(paths, resize), batch_size=None,
                                         shuffle=False, num_workers=num_workers)
    buf: list[torch.Tensor] = []
    idx: list[int] = []
    for x, i in loader:
        if buf and (x.shape != buf[0].shape or len(buf) == batch_size):
            yield torch.stack(buf), idx
            buf, idx = [], []
        buf.append(x)
        idx.append(int(i))
    if buf:
        yield torch.stack(buf), idx


# --------------------------------------------------------------------------
# Revisión rápida de los datos descargados
# --------------------------------------------------------------------------
def main(argv=None):
    """python -m vpr.data data  ->  cuenta imágenes y positivos de cada dataset."""
    import argparse
    ap = argparse.ArgumentParser(description="Revisa que los datasets estén donde el código los busca")
    ap.add_argument("data_root", nargs="?", default="data")
    args = ap.parse_args(argv)
    esperado = {"gardens": (200, 200), "baidu": (689, 2292)}
    for name, (n_db, n_q) in esperado.items():
        try:
            ds = load_dataset(name, args.data_root)
        except (FileNotFoundError, ValueError) as e:
            print(f"{name}: FALTA ({e})")
            continue
        ok = "OK" if (ds.n_db, ds.n_q) == (n_db, n_q) else f"DISTINTO del paper ({n_db} y {n_q})"
        w, h = Image.open(ds.db_paths[0]).size
        print(f"{ds.summary()}; primera imagen {w}x{h}; {ok}")
    try:
        print(f"17places: {len(vocabulary_images('17places', args.data_root))} imágenes de referencia")
    except FileNotFoundError as e:
        print(f"17places: FALTA ({e}). Se usará el vocabulario por mapa.")


if __name__ == "__main__":
    main()
