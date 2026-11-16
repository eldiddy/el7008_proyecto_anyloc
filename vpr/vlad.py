"""Agregación de características de parches en un descriptor global.

VLAD (Vector of Locally Aggregated Descriptors, Jégou et al. 2010) resume
los P parches de una imagen usando el vocabulario de K centros:
1. cada parche se asigna a su centro más cercano (asignación dura),
2. para cada centro se suman los residuos (parche - centro) de sus parches,
3. cada una de esas K sumas se normaliza (intra-normalización),
4. se concatenan en un vector de K*D y se normaliza el total.
Dos imágenes del mismo lugar tienen parches parecidos repartidos de forma
parecida entre los centros, así que sus VLAD apuntan en direcciones
parecidas y la similitud coseno entre ellos es alta.

Diferencia con el original (mejora del plan): el original arma VLAD imagen
por imagen, calcula el residuo de cada parche contra todos los centros (un
tensor de P x K x D) y recorre los centros con un loop. Aquí se usa que
  sum_{p en k} (x_p - c_k) = (sum_{p en k} x_p) - n_k c_k,
así que basta una suma por índices (index_add) y un conteo por cluster, para
un lote completo de imágenes y sin loops. La memoria baja de P*K*D a K*D por
imagen.

También están GeM y el token CLS, que son las agregaciones sin vocabulario
del experimento E7.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def hard_assign(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """x [B, P, D] y centros [K, D], ambos de norma 1. Devuelve etiquetas [B, P]."""
    return torch.einsum("bpd,kd->bpk", x, centers).argmax(dim=-1)


def vlad(x: torch.Tensor, centers: torch.Tensor, intra_norm: bool = True,
         power_norm: float | None = None) -> torch.Tensor:
    """VLAD con asignación dura para un lote.

    x:        [B, P, D] características de los parches (cualquier norma; se normalizan).
    centers:  [K, D] centros del vocabulario, norma 1.
    intra_norm: normalizar cada bloque de K por separado (como el paper).
    power_norm: si es un número a, aplica sign(v)|v|^a a cada componente antes
                de la intra-normalización (variante opcional E8, a = 0.5 es la
                raíz con signo). None la desactiva, como en el paper.
    Devuelve [B, K*D] en float32, de norma 1.
    Un centro sin parches asignados deja su bloque en cero.
    """
    x = F.normalize(x.float(), dim=-1)
    C = centers.float().to(x.device)
    B, P, D = x.shape
    K = C.shape[0]
    labels = hard_assign(x, C)                                    # [B, P]
    flat = (labels + K * torch.arange(B, device=x.device)[:, None]).reshape(-1)  # índice (imagen, cluster)
    sums = torch.zeros(B * K, D, device=x.device).index_add_(0, flat, x.reshape(-1, D))
    counts = torch.bincount(flat, minlength=B * K).float()
    v = (sums - counts[:, None] * C.repeat(B, 1)).reshape(B, K, D)  # suma de residuos por cluster
    if power_norm is not None:
        v = v.sign() * v.abs().pow(power_norm)
    if intra_norm:
        v = F.normalize(v, dim=-1)                                # un bloque vacío queda en cero
    return F.normalize(v.reshape(B, K * D), dim=-1)


def gem(x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
    """Generalized Mean pooling sobre los parches: (promedio de x^p)^(1/p).

    Las facetas pueden tener componentes negativas, así que se recorta a eps
    antes de elevar, como en la definición original de GeM (Radenović et al.).
    Devuelve [B, D] de norma 1.
    """
    x = F.normalize(x.float(), dim=-1).clamp_min(eps)
    return F.normalize(x.pow(p).mean(dim=1).pow(1.0 / p), dim=-1)
