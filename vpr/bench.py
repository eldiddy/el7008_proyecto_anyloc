"""Prueba corta en la GPU antes de lanzar un experimento largo.

Carga el modelo de la configuración (esto también descarga los pesos la
primera vez), toma el tamaño real de la primera imagen de cada dataset con su
política de tamaño y pasa lotes de ese tamaño por la red. Reporta milisegundos
por imagen y memoria máxima de la GPU, y estima cuántos minutos tomará la
extracción completa. Si algo no cabe en 6 GB, aparece aquí en un minuto y no
a la mitad de la corrida.

Uso:
    python -m vpr.bench configs/e1_reproduccion.yaml
    python -m vpr.bench configs/e1_reproduccion.yaml --set batch_size=2
"""
from __future__ import annotations

import argparse
import time

import torch

from .backbone import FacetKey, build_extractor
from .config import load_configs
from .data import Resize, load_dataset, preprocess
from .run import log, plan_vocabularies, resolve_device


@torch.no_grad()
def time_forward(ext, shape, batch_size, device, reps=3) -> tuple[float, float]:
    """(ms por imagen, GB máximos) para lotes aleatorios de forma [B, 3, H, W]."""
    x = torch.randn(batch_size, *shape, device=device, dtype=ext.dtype)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    ext(x)                                   # calentamiento
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        ext(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms = 1000.0 * (time.time() - t0) / (reps * batch_size)
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
    return ms, mem


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tiempo y memoria de la extracción para una configuración")
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR")
    args = ap.parse_args(argv)
    cfg = load_configs(args.config, args.set)[0]
    device = resolve_device(cfg)
    if device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        log(f"GPU {p.name}, {p.total_memory / 1e9:.1f} GB")
    fkeys = [FacetKey(l, f) for l in cfg.layers for f in cfg.facets]
    need_cls = "cls" in cfg.aggregations
    t0 = time.time()
    ext = build_extractor(cfg.model, fkeys, need_cls, device, cfg.fp16, cfg.dinov2_repo, cfg.pretrained)
    log(f"Modelo {cfg.model} cargado en {time.time() - t0:.0f} s, {len(ext.blocks)} bloques, {ext.dtype}")
    if device.startswith("cuda"):
        log(f"Memoria del modelo: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    jobs = []   # (descripción, ruta de ejemplo, política, número de imágenes)
    plans, _ = plan_vocabularies(cfg)
    if "vlad" in cfg.aggregations:
        for vname, paths in plans.items():
            jobs.append((f"vocabulario {vname}", paths[0], Resize(cfg.vocab.resize), len(paths)))
    for name in cfg.datasets:
        ds = load_dataset(name, cfg.data_root)
        jobs.append((name, ds.db_paths[0], Resize(cfg.eval_resize.get(name, "native")), ds.n_db + ds.n_q))

    total_min = 0.0
    for desc, path, resize, n in jobs:
        shape = tuple(preprocess(path, resize).shape)
        try:
            ms, mem = time_forward(ext, shape, cfg.batch_size, device)
        except torch.cuda.OutOfMemoryError:
            log(f"{desc}: SIN MEMORIA con lotes de {cfg.batch_size} a {shape[1]}x{shape[2]}. "
                f"Probar con --set batch_size=1")
            torch.cuda.empty_cache()
            continue
        minutes = ms * n / 60000.0
        total_min += minutes
        log(f"{desc}: {shape[1]}x{shape[2]} px, {(shape[1] // 14) * (shape[2] // 14)} parches, "
            f"{ms:.0f} ms/imagen, {mem:.2f} GB máx., {n} imágenes ~ {minutes:.1f} min")
    log(f"Extracción total estimada (solo la red): {total_min:.0f} min. "
        f"El k-means y la lectura de imágenes van aparte.")


if __name__ == "__main__":
    main()
