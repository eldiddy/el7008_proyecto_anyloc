"""Búsqueda del vecino más cercano y Recall@N.

Para cada consulta se ordenan las imágenes de la base por similitud coseno
con su descriptor y se guardan las k primeras. Recall@N es el porcentaje de
consultas para las que al menos una de las N primeras es un positivo. Se
divide por el total de consultas, como el original, así que una consulta sin
positivos cuenta como error.

Con bases de cientos a pocos miles de imágenes la búsqueda exhaustiva es un
producto de matrices que tarda milisegundos, así que no se usa faiss (D8).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def topk(db: torch.Tensor, q: torch.Tensor, k: int, device: str = "cpu",
         chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Índices y similitudes de los k vecinos de cada consulta.

    db: [N_db, F], q: [N_q, F]. Se normalizan aquí por si no venían normalizados.
    Devuelve (idx [N_q, k] int64, sim [N_q, k] float32), ordenados de mayor a menor.
    """
    k = min(k, db.shape[0])
    D = F.normalize(db.float(), dim=1).to(device)
    idx, sim = [], []
    for s in range(0, q.shape[0], chunk):
        Q = F.normalize(q[s:s + chunk].float(), dim=1).to(device)
        S = Q @ D.T                                   # [n, N_db]
        val, ind = S.topk(k, dim=1)
        idx.append(ind.cpu())
        sim.append(val.cpu())
    return torch.cat(idx).numpy(), torch.cat(sim).numpy()


def recall_at(idx: np.ndarray, positives: Sequence[np.ndarray], ns: Sequence[int]) -> dict[int, float]:
    """Recall@N en porcentaje para cada N de ns."""
    hits = np.array([[np.isin(row[:n], pos).any() for n in ns] for row, pos in zip(idx, positives)])
    return {n: 100.0 * hits[:, j].mean() for j, n in enumerate(ns)}


# --------------------------------------------------------------------------
# Rankings guardados (los usa el re-ranking de vpr/rerank.py)
# --------------------------------------------------------------------------
def ranking_file(rankings_dir: str | Path, dataset: str, tag: str) -> Path:
    return Path(rankings_dir) / f"{dataset}__{tag}.npz"


def save_ranking(rankings_dir: str | Path, dataset: str, tag: str, idx: np.ndarray, sim: np.ndarray,
                 db_paths: Sequence[str], q_paths: Sequence[str]) -> Path:
    """Guarda los k primeros candidatos de cada consulta.

    Pesa unos KB y permite re-rankear en CPU sin volver a calcular los
    descriptores globales. Las rutas van dentro para comprobar después que el
    ranking corresponde a las mismas imágenes y en el mismo orden.
    """
    f = ranking_file(rankings_dir, dataset, tag)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, idx=idx.astype(np.int32), sim=sim.astype(np.float32),
             db_paths=np.array(db_paths), q_paths=np.array(q_paths))
    return f


def load_ranking(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
