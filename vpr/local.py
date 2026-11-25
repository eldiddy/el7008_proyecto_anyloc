"""Características locales (SIFT y XFeat) para los baselines y el re-ranking.

Una característica local es un punto de la imagen (posición, y en SIFT
también escala y orientación) con un descriptor de su vecindad. Se usan en
dos partes de la parte 2:
- BoVW y VLAD-SIFT resumen los descriptores SIFT de una imagen en un solo
  vector, igual que AnyLoc resume los parches de DINOv2.
- El re-ranking busca calces entre la consulta y cada candidato y cuenta
  cuántos son geométricamente consistentes.

SIFT se usa como en la Tarea 2 (cv2.SIFT_create). Para buscar y agregar se
aplica RootSIFT (Arandjelović y Zisserman, "Three things everyone should know
to improve object retrieval", CVPR 2012): normalizar el descriptor con L1 y
sacar raíz. Con eso el producto punto entre descriptores equivale al kernel
de Hellinger, que compara histogramas mejor que la distancia euclidiana, y
los descriptores quedan con norma L2 igual a 1, que es lo que esperan
vpr/kmeans.py y vpr/vlad.py.

Los descriptores se guardan en caché como uint8 (SIFT ya viene cuantizado a
0..255), porque con 2000 puntos por imagen Baidu Mall completo pesa ~0.8 GB
así y ~3 GB en float32.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

from .data import Resize


@dataclass
class LocalFeatures:
    """Puntos y descriptores de una imagen.

    xy:    [N, 2] float32, posición (x, y) en píxeles de la imagen redimensionada.
    size:  [N] float32, diámetro del punto (escala). Cero si el detector no la da.
    angle: [N] float32, orientación en grados. Cero si el detector no la da.
    desc:  [N, D] descriptor crudo (uint8 para SIFT, float16 para XFeat).
    hw:    (alto, ancho) de la imagen en la que se detectaron.
    """
    xy: np.ndarray
    size: np.ndarray
    angle: np.ndarray
    desc: np.ndarray
    hw: tuple[int, int]

    def __len__(self):
        return len(self.xy)


def load_gray(src: str | np.ndarray, resize: Resize) -> np.ndarray:
    """Imagen en escala de grises con la misma política de tamaño que la evaluación.

    src es la ruta de un archivo o una imagen RGB uint8 [H, W, 3] en memoria.
    El archivo se lee en color y se convierte igual que la imagen en memoria,
    para que el nodo de ROS 2 vea exactamente los mismos grises que la
    evaluación offline. No se recorta a múltiplos de 14: eso solo lo necesita
    DINOv2. Para achicar se usa INTER_AREA, que promedia y no genera aliasing.
    """
    if isinstance(src, np.ndarray):
        img = src if src.ndim == 2 else cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    else:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(src)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    tw, th = resize.target_size(w, h)
    if (tw, th) != (w, h):
        interp = cv2.INTER_AREA if tw * th < w * h else cv2.INTER_LINEAR
        img = cv2.resize(img, (tw, th), interpolation=interp)
    return img


# --------------------------------------------------------------------------
# SIFT
# --------------------------------------------------------------------------
def sift(gray: np.ndarray, max_kp: int = 2000) -> LocalFeatures:
    """SIFT de OpenCV, quedándose con los max_kp puntos de mayor respuesta."""
    det = cv2.SIFT_create(nfeatures=max_kp)
    kps, desc = det.detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return LocalFeatures(np.zeros((0, 2), np.float32), np.zeros(0, np.float32),
                             np.zeros(0, np.float32), np.zeros((0, 128), np.uint8), gray.shape[:2])
    xy = np.array([k.pt for k in kps], np.float32)
    size = np.array([k.size for k in kps], np.float32)
    angle = np.array([k.angle for k in kps], np.float32)
    return LocalFeatures(xy, size, angle, np.clip(desc, 0, 255).astype(np.uint8), gray.shape[:2])


def root_sift(desc: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """RootSIFT: normalización L1 y raíz. Devuelve float32 con norma L2 = 1 por fila."""
    d = desc.astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + eps
    return np.sqrt(d)


# --------------------------------------------------------------------------
# XFeat
# --------------------------------------------------------------------------
class XFeat:
    """Envoltorio de XFeat (Potje et al., "XFeat: Accelerated Features for
    Lightweight Image Matching", CVPR 2024), cargado desde su repositorio con
    torch.hub. Entrega hasta top_k puntos con descriptores de 64 valores de
    norma 1. No da escala ni orientación, así que con XFeat solo sirve la
    verificación con matriz fundamental (ver vpr/rerank.py).
    """

    REPO = "verlab/accelerated_features"

    def __init__(self, top_k: int = 2000, local_repo: str | None = None):
        # Igual que DINOv2: se usa un clon local si existe (XFEAT_REPO o
        # third_party/accelerated_features, lo deja scripts/setup_env.sh) y si
        # no se descarga de GitHub. XFeat elige solo la GPU si hay una.
        local_repo = local_repo or os.environ.get("XFEAT_REPO") or str(
            Path(__file__).resolve().parents[1] / "third_party" / "accelerated_features")
        if Path(local_repo, "hubconf.py").exists():
            # El clon trae los pesos en weights/xfeat.pt, así que no se descargan.
            self.model = torch.hub.load(local_repo, "XFeat", source="local", pretrained=False, top_k=top_k)
            w = Path(local_repo, "weights", "xfeat.pt")
            self.model.net.load_state_dict(torch.load(w, map_location=self.model.dev))
        else:
            self.model = torch.hub.load(self.REPO, "XFeat", pretrained=True, top_k=top_k,
                                        trust_repo=True, skip_validation=True)
        self.model.eval()
        self.top_k = top_k

    @torch.no_grad()
    def __call__(self, gray: np.ndarray) -> LocalFeatures:
        x = torch.from_numpy(gray).float()[None, None] / 255.0     # [1, 1, H, W] en 0..1
        out = self.model.detectAndCompute(x, top_k=self.top_k)[0]
        xy = out["keypoints"].cpu().numpy().astype(np.float32)
        desc = out["descriptors"].cpu().numpy().astype(np.float16)
        n = len(xy)
        return LocalFeatures(xy, np.zeros(n, np.float32), np.zeros(n, np.float32), desc, gray.shape[:2])


# --------------------------------------------------------------------------
# Caché por dataset
# --------------------------------------------------------------------------
def _cache_file(cache_dir: str | Path, kind: str, paths: Sequence[str], resize: Resize, max_kp: int) -> Path:
    # v2: los grises salen de leer en color y convertir (ver load_gray)
    key = hashlib.sha1(json.dumps({"v": 2, "kind": kind, "n": len(paths), "first": paths[0] if paths else "",
                                   "last": paths[-1] if paths else "", "resize": resize.spec,
                                   "max_kp": max_kp}).encode()).hexdigest()[:16]
    return Path(cache_dir) / "local" / f"{kind}_{key}.pt"


def extract_all(paths: Sequence[str], kind: str, resize: Resize, max_kp: int = 2000,
                cache_dir: str | Path = "cache", log=print) -> list[LocalFeatures]:
    """Características locales de una lista de imágenes, con caché en disco.

    kind: "sift" o "xfeat". La caché depende de las rutas, el tamaño y el
    número de puntos, así que cambiar cualquiera de ellos vuelve a extraer.
    """
    f = _cache_file(cache_dir, kind, paths, resize, max_kp)
    if f.exists():
        log(f"  {kind}: {len(paths)} imágenes desde la caché")
        return [LocalFeatures(**d) for d in torch.load(f, weights_only=False)]
    if kind == "sift":
        fn = lambda g: sift(g, max_kp)
    elif kind == "xfeat":
        fn = XFeat(max_kp)
    else:
        raise ValueError(f"Característica local desconocida: {kind}")
    feats = []
    for i, p in enumerate(paths):
        feats.append(fn(load_gray(p, resize)))
        if (i + 1) % 500 == 0:
            log(f"  {kind}: {i + 1}/{len(paths)} imágenes")
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save([vars(x) for x in feats], f)
    return feats
