"""Baselines clásicos sobre SIFT: bolsa de palabras visuales (BoVW) y VLAD.

Los dos resumen los descriptores SIFT de una imagen en un solo vector usando
un vocabulario de centros obtenido con k-means. Lo que cambia es qué se guarda
de cada centro:
- BoVW (Sivic y Zisserman, "Video Google", ICCV 2003) cuenta cuántos
  descriptores caen en cada centro ("palabra visual"). El histograma se pesa
  con tf-idf: las palabras que aparecen en casi todas las imágenes de la base
  (cielo, piso) distinguen poco y pesan menos.
- VLAD (Jégou et al., CVPR 2010) suma, para cada centro, los residuos de los
  descriptores que caen en él. Guarda hacia dónde se desvían del centro y no
  solo cuántos son, por eso con pocos centros (K=64) describe más que BoVW
  con miles de palabras.

VLAD-SIFT usa exactamente vpr/kmeans.py y vpr/vlad.py, los mismos que AnyLoc.
Lo único distinto es el descriptor local (RootSIFT de 128 valores en vez de la
faceta value de DINOv2 de 1536), así que la comparación aísla el efecto de
las características de DINOv2.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .kmeans import assign, spherical_kmeans
from .local import LocalFeatures, root_sift
from .vlad import vlad


def sample_descriptors(feats: Sequence[LocalFeatures], max_desc: int, seed: int = 0) -> torch.Tensor:
    """RootSIFT de las imágenes de la base, submuestreados a max_desc en total.

    Con 689 imágenes x 2000 puntos hay ~1.4 millones de descriptores. Una
    submuestra uniforme de 200 mil da prácticamente los mismos centros y el
    k-means corre en segundos en vez de minutos.
    """
    X = np.concatenate([root_sift(f.desc) for f in feats if len(f)])
    if len(X) > max_desc:
        rng = np.random.default_rng(seed)
        X = X[rng.choice(len(X), max_desc, replace=False)]
    return torch.from_numpy(X)


def fit_vocabulary(feats: Sequence[LocalFeatures], K: int, max_desc: int = 200_000,
                   n_init: int = 3, max_iter: int = 100, tol: float = 1e-4, seed: int = 0,
                   device: str = "cpu") -> torch.Tensor:
    """Centros [K, 128] con k-means esférico sobre RootSIFT (norma 1, como los parches de DINOv2)."""
    X = sample_descriptors(feats, max_desc, seed)
    res = spherical_kmeans(X, K, n_init=n_init, max_iter=max_iter, tol=tol, seed=seed, device=device)
    return res.centers


# --------------------------------------------------------------------------
# BoVW
# --------------------------------------------------------------------------
def word_counts(feats: Sequence[LocalFeatures], centers: torch.Tensor, device: str = "cpu") -> torch.Tensor:
    """Histograma de palabras de cada imagen: [N_imgs, K] con conteos."""
    K = centers.shape[0]
    C = centers.float().to(device)
    H = torch.zeros(len(feats), K)
    for i, f in enumerate(feats):
        if len(f) == 0:
            continue
        labels, _ = assign(torch.from_numpy(root_sift(f.desc)), C, device)
        H[i] = torch.bincount(labels.cpu(), minlength=K).float()
    return H


def idf_weights(db_counts: torch.Tensor) -> torch.Tensor:
    """idf_k = log((N + 1) / (n_k + 1)), con n_k = imágenes de la base que contienen la palabra k.

    El +1 evita dividir por cero con palabras que no aparecen en la base.
    Se calcula solo con la base: las consultas no se conocen de antemano.
    """
    N = db_counts.shape[0]
    df = (db_counts > 0).sum(dim=0).float()
    return torch.log((N + 1) / (df + 1))


def bovw(counts: torch.Tensor, idf: torch.Tensor) -> torch.Tensor:
    """Descriptor tf-idf de norma 1: (conteo / total de descriptores) x idf."""
    tf = counts / counts.sum(dim=1, keepdim=True).clamp_min(1)
    return F.normalize(tf * idf, dim=1)


# --------------------------------------------------------------------------
# VLAD sobre SIFT
# --------------------------------------------------------------------------
def vlad_sift(feats: Sequence[LocalFeatures], centers: torch.Tensor, intra_norm: bool = True,
              power_norm: float | None = None, device: str = "cpu") -> torch.Tensor:
    """VLAD de cada imagen con su número propio de descriptores: [N_imgs, K*128].

    vpr.vlad.vlad trabaja por lotes con el mismo número de parches por imagen.
    Con SIFT cada imagen tiene una cantidad distinta de puntos, así que se
    llama de a una imagen. Una imagen sin puntos queda con un vector de ceros.
    """
    K, D = centers.shape
    out = torch.zeros(len(feats), K * D)
    C = centers.to(device)
    for i, f in enumerate(feats):
        if len(f) == 0:
            continue
        x = torch.from_numpy(root_sift(f.desc))[None].to(device)     # [1, P, 128]
        out[i] = vlad(x, C, intra_norm, power_norm)[0].cpu()
    return out
