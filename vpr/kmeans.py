"""k-means esférico en PyTorch, para construir el vocabulario de VLAD.

El vocabulario son K centros en el espacio de las características de los
parches. Como las características se normalizan (norma 1), se comparan por
similitud coseno, y el k-means correspondiente es el "esférico": cada punto
se asigna al centro con mayor producto punto y cada centro es el promedio de
sus puntos, vuelto a normalizar. Es lo que hace el original con distancia
coseno, pero escrito aquí desde cero (decisión D6), con:
- inicialización k-means++ (los centros iniciales se eligen lejos entre sí),
- varias reinicializaciones, quedándose con la de menor inercia,
- semilla fija, para que el vocabulario sea reproducible,
- datos que pueden quedar en la CPU y procesarse por bloques en la GPU, porque
  con 6 GB de VRAM no caben juntos el modelo y todos los parches.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class KMeansResult:
    centers: torch.Tensor   # [K, D] float32, norma 1, en CPU
    inertia: float          # suma de (1 - coseno al centro asignado)
    n_iter: int
    n_init_used: int


def _chunks(n: int, size: int):
    for s in range(0, n, size):
        yield s, min(n, s + size)


def assign(X: torch.Tensor, C: torch.Tensor, device: str, chunk: int = 65536):
    """Centro más cercano por coseno para cada fila de X.

    X: [N, D] con filas de norma 1 (en cualquier dispositivo).
    C: [K, D] con filas de norma 1, en `device`.
    Devuelve (labels [N] long, sims [N] float32), en `device`.
    """
    labels, sims = [], []
    for s, e in _chunks(X.shape[0], chunk):
        x = X[s:e].to(device, non_blocking=True).float()
        sim = x @ C.T                       # [n, K]
        best, lab = sim.max(dim=1)
        labels.append(lab)
        sims.append(best)
    return torch.cat(labels), torch.cat(sims)


def _normalize_rows(X: torch.Tensor, chunk: int, pin: bool = False) -> torch.Tensor:
    """Normaliza filas por bloques, sin crear una copia en float32 de todo X.

    Con pin=True (datos en CPU y k-means en GPU) la copia se deja en memoria
    fijada ("pinned"), que se copia a la GPU más rápido en cada iteración.
    """
    if pin and X.device.type == "cpu":
        out = torch.empty(X.shape, dtype=X.dtype, pin_memory=True)
    else:
        out = torch.empty_like(X)
    for s, e in _chunks(X.shape[0], chunk):
        out[s:e] = F.normalize(X[s:e].float(), dim=1).to(X.dtype)
    return out


def _accumulate(X: torch.Tensor, C: torch.Tensor, device: str, chunk: int):
    """Una pasada de Lloyd: asigna cada punto y suma los puntos de cada centro.

    Asignar y sumar en el mismo recorrido hace que cada bloque de X viaje a
    la GPU una sola vez por iteración, que es lo que domina el tiempo cuando
    X no cabe en la GPU.
    Devuelve (sumas [K, D], conteos [K], similitud de cada punto a su centro [N]).
    """
    K = C.shape[0]
    S = torch.zeros_like(C)
    counts = torch.zeros(K, dtype=torch.long, device=C.device)
    sims = []
    for s, e in _chunks(X.shape[0], chunk):
        x = X[s:e].to(device, non_blocking=True).float()
        best, lab = (x @ C.T).max(dim=1)
        S.index_add_(0, lab, x)
        counts += torch.bincount(lab, minlength=K)
        sims.append(best)
    return S, counts, torch.cat(sims)


def _kmeanspp(X: torch.Tensor, K: int, device: str, gen: torch.Generator, chunk: int) -> torch.Tensor:
    """Inicialización k-means++ en la esfera.

    El primer centro es un punto al azar. Cada centro siguiente se sortea con
    probabilidad proporcional a la distancia al cuadrado al centro más cercano
    ya elegido; en la esfera esa distancia es 2 - 2 cos.
    """
    N = X.shape[0]
    first = torch.randint(N, (1,), generator=gen).item()
    C = X[first:first + 1].to(device).float()
    best_sim = None
    for _ in range(1, K):
        _, s_new = assign(X, C[-1:], device, chunk)
        best_sim = s_new if best_sim is None else torch.maximum(best_sim, s_new)
        d2 = (2.0 - 2.0 * best_sim).clamp_min(0)
        if float(d2.sum()) == 0.0:          # todos los puntos coinciden con algún centro
            nxt = torch.randint(N, (1,), generator=gen).item()
        else:
            nxt = torch.multinomial(d2.cpu(), 1, generator=gen).item()
        C = torch.cat([C, X[nxt:nxt + 1].to(device).float()])
    return F.normalize(C, dim=1)


def spherical_kmeans(X: torch.Tensor, K: int, n_init: int = 3, max_iter: int = 100,
                     tol: float = 1e-4, seed: int = 0, device: str = "cpu",
                     chunk: int = 65536, init_sample: int = 100_000,
                     verbose: bool = False) -> KMeansResult:
    """Ajusta K centros sobre X [N, D].

    X puede estar en CPU (incluso en float16) y se procesa por bloques en
    `device`. Se normaliza por filas antes de empezar. El criterio de parada
    es que el mayor desplazamiento de un centro (1 - coseno entre el centro
    viejo y el nuevo) sea menor que tol.
    """
    if X.shape[0] < K:
        raise ValueError(f"Hay {X.shape[0]} puntos y se pidieron {K} clusters")
    X = _normalize_rows(X, chunk, pin=str(device).startswith("cuda"))
    gen = torch.Generator().manual_seed(seed)
    best: KMeansResult | None = None
    for run in range(n_init):
        # k-means++ sobre una submuestra: con cientos de miles de puntos el
        # resultado es equivalente y evita K pasadas completas por los datos.
        sub = torch.randperm(X.shape[0], generator=gen)[:init_sample]
        C = _kmeanspp(X[sub], K, device, gen, chunk)
        for it in range(1, max_iter + 1):
            # Nuevo centro = suma de sus puntos, normalizada (promedio en la esfera).
            S, counts, sims = _accumulate(X, C, device, chunk)
            empty = (counts == 0).nonzero().flatten()
            if len(empty):
                # Un cluster vacío se reinicia en los puntos peor representados.
                far = torch.argsort(sims)[: len(empty)]
                S[empty] = X[far.cpu()].to(device).float()
            C_new = F.normalize(S, dim=1)
            shift = (1.0 - (C_new * C).sum(dim=1)).max().item()
            C = C_new
            if shift < tol:
                break
        _, sims = assign(X, C, device, chunk)
        inertia = float((1.0 - sims).sum())
        if verbose:
            print(f"  k-means K={K} inicio {run + 1}/{n_init}: {it} iteraciones, inercia {inertia:.1f}")
        if best is None or inertia < best.inertia:
            best = KMeansResult(C.cpu(), inertia, it, run)
    return best
