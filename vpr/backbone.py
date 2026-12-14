"""Extracción de características densas de DINOv2 por capa y faceta.

DINOv2 es un Vision Transformer: la imagen se corta en parches de 14x14 px,
cada parche se convierte en un token y los tokens pasan por una pila de
bloques. Dentro de cada bloque, la atención calcula tres proyecciones de cada
token, query, key y value. AnyLoc llama "facetas" a esas tres proyecciones y
a la salida del bloque ("token"), y muestra que la faceta value de una capa
intermedia describe mejor un lugar que la salida final de la red.

Diferencias con el código original (decisión D3 del plan):
- El original registra un hook y corre la red completa. Aquí el forward se
  recorre bloque a bloque y se detiene en la última capa pedida, así que con
  la capa 31 de ViT-G (40 bloques, índices 0 a 39) no se calculan los últimos 8.
- Se pueden pedir varias capas y facetas en una sola pasada, lo que abarata
  los barridos de capa y faceta.
- Los bloques que no se usan se eliminan del modelo para no ocupar memoria
  de GPU (importante con 6 GB).
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FACETS = ("query", "key", "value", "token")
NUM_BLOCKS = {"dinov2_vits14": 12, "dinov2_vitb14": 12, "dinov2_vitl14": 24, "dinov2_vitg14": 40}
EMBED_DIM = {"dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024, "dinov2_vitg14": 1536}

# Versión fijada del repositorio de DINOv2 (decisión D2). Es el commit del
# clon con el que se desarrolló y probó este código.
DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def load_dinov2(name: str = "dinov2_vitg14", local_repo: str | None = None,
                pretrained: bool = True) -> nn.Module:
    """Carga DINOv2 con torch.hub.

    Si local_repo apunta a un clon del repositorio de Meta (lo deja el script
    de instalación en third_party/dinov2, ya en el commit fijado), se carga de
    ahí. Si no, se descarga de GitHub en el commit fijado. Los pesos siempre
    vienen del servidor de Meta y quedan en la caché de torch.hub.
    """
    # Sin xFormers DINOv2 avisa y usa scaled_dot_product_attention de PyTorch,
    # que en GPU ya elige un kernel de memoria eficiente. El aviso no es un error.
    warnings.filterwarnings("ignore", message="xFormers is not available")
    local_repo = local_repo or os.environ.get("DINOV2_REPO")
    if local_repo and Path(local_repo).is_dir():
        model = torch.hub.load(local_repo, name, source="local", pretrained=pretrained)
    else:
        model = torch.hub.load(f"{DINOV2_REPO}:{DINOV2_COMMIT}", name, pretrained=pretrained,
                               skip_validation=True, trust_repo=True)
    return model.eval()


def flat_blocks(model: nn.Module) -> list[nn.Module]:
    """Lista plana de bloques.

    Con block_chunks > 0 DINOv2 agrupa los bloques en trozos rellenados con
    nn.Identity, así que se aplanan y se descartan los rellenos.
    """
    out = []
    for b in model.blocks:
        if isinstance(b, nn.ModuleList):
            out.extend(m for m in b if not isinstance(m, nn.Identity))
        else:
            out.append(b)
    return out


@dataclass(frozen=True)
class FacetKey:
    layer: int   # índice del bloque, desde 0 (la "capa 31" del paper es blocks[31])
    facet: str   # query, key, value o token

    def __str__(self):
        return f"L{self.layer}-{self.facet}"


class FacetExtractor(nn.Module):
    """Devuelve las facetas pedidas para un lote de imágenes en un solo forward.

    forward(x) recibe x de forma [B, 3, H, W] con H y W múltiplos de 14 y
    devuelve un diccionario {FacetKey: tensor [B, P, D]}, con P = (H/14)(W/14)
    parches (sin el token CLS ni registros) y D la dimensión del modelo.
    Si need_cls es True también devuelve "cls": [B, D], el token CLS de la
    salida final normalizada, que es el descriptor global de DINOv2 (fila CLS de E1).
    """

    def __init__(self, model: nn.Module, keys: list[FacetKey], need_cls: bool = False):
        super().__init__()
        for k in keys:
            if k.facet not in FACETS:
                raise ValueError(f"Faceta desconocida: {k.facet}")
        self.keys = sorted(set(keys), key=lambda k: (k.layer, k.facet))
        self.need_cls = need_cls
        blocks = flat_blocks(model)
        last = len(blocks) - 1 if need_cls else max(k.layer for k in self.keys)
        if last >= len(blocks):
            raise ValueError(f"El modelo tiene {len(blocks)} bloques y se pidió el {last}")
        self.blocks = nn.ModuleList(blocks[: last + 1])   # los bloques sobrantes se liberan
        model.blocks = nn.ModuleList()                     # el modelo ya no los referencia
        self.norm = model.norm if need_cls else None
        self.n_prefix = 1 + int(getattr(model, "num_register_tokens", 0))  # CLS + registros
        # El embedding de parches y de posición se reutiliza del modelo original
        # (prepare_tokens_with_masks). Se guarda en una lista para que no quede
        # registrado dos veces como submódulo; build_extractor lo mueve a la GPU.
        self._model = [model]
        self.prepare_tokens = model.prepare_tokens_with_masks
        self.by_layer: dict[int, list[str]] = {}
        for k in self.keys:
            self.by_layer.setdefault(k.layer, []).append(k.facet)

    @staticmethod
    def _qkv(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Proyecciones q, k y v del bloque: [B, N, 3, D].

        Es la misma cuenta que hace la atención de DINOv2 por dentro: normaliza
        la entrada (norm1) y aplica la capa lineal qkv. Su salida de tamaño 3D
        está ordenada como [q | k | v], cada una con las cabezas concatenadas.
        """
        B, N, D = x.shape
        return block.attn.qkv(block.norm1(x)).reshape(B, N, 3, D)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        out: dict = {}
        t = self.prepare_tokens(x)                     # [B, 1 + R + P, D]
        for i, block in enumerate(self.blocks):
            facets = self.by_layer.get(i, ())
            if any(f != "token" for f in facets):
                qkv = self._qkv(block, t)
                for j, f in enumerate(("query", "key", "value")):
                    if f in facets:
                        out[FacetKey(i, f)] = qkv[:, self.n_prefix:, j, :]
            t = block(t)                               # el bloque completo (atención + MLP)
            if "token" in facets:
                out[FacetKey(i, "token")] = t[:, self.n_prefix:, :]
        if self.need_cls:
            out["cls"] = self.norm(t)[:, 0, :]
        return out


def build_extractor(model_name: str, keys: list[FacetKey], need_cls: bool, device: str,
                    fp16: bool, local_repo: str | None = None, pretrained: bool = True) -> FacetExtractor:
    """Carga el modelo, recorta los bloques que no se usan y lo mueve al dispositivo.

    En la GPU se usa float16 (la RTX 2060 y la T4 no soportan bfloat16). En CPU
    se queda en float32, porque float16 en CPU es lento e impreciso.
    """
    model = load_dinov2(model_name, local_repo=local_repo, pretrained=pretrained)
    ext = FacetExtractor(model, keys, need_cls=need_cls)
    dtype = torch.float16 if (fp16 and device.startswith("cuda")) else torch.float32
    ext._model[0].to(device=device, dtype=dtype)
    ext.to(device=device, dtype=dtype)
    ext.dtype = dtype
    return ext


def l2n(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Normalización L2 en float32 (en float16 la suma de cuadrados puede desbordar)."""
    return F.normalize(x.float(), dim=dim)
