"""Ejecuta un experimento de punta a punta y agrega sus resultados a un CSV.

Uso:
    python -m vpr.run configs/e1_reproduccion.yaml
    python -m vpr.run configs/e1_reproduccion.yaml --set device=cpu --set batch_size=1

Etapas (ver el diagrama del README):
1. Carga DINOv2 recortado hasta la última capa necesaria.
2. Vocabulario: extrae las facetas de las imágenes de la base que definen el
   vocabulario (las tres bases del dominio interior, o la base de cada
   dataset) y ajusta un k-means por cada (capa, faceta, K).
3. Descriptores: para cada dataset de evaluación extrae las facetas de base y
   consultas y las agrega (VLAD, GeM o CLS) en el mismo recorrido.
4. Búsqueda y Recall@N, y una fila por configuración en el CSV.

Los centros y los descriptores se guardan en cache_dir con un nombre que
depende de toda la configuración que los define, así que repetir una corrida
o extender un barrido no recalcula lo que ya existe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import zlib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from .backbone import DINOV2_COMMIT, FacetKey, build_extractor, l2n
from .config import ExperimentConfig, load_configs
from .data import Resize, iter_batches, load_dataset, vocabulary_images
from .kmeans import spherical_kmeans
from .retrieval import recall_at, save_ranking, topk
from .vlad import gem, vlad

# Los parches de un vocabulario se suben enteros a la GPU si pesan menos que
# esta fracción de la memoria libre; si no, el k-means los lee por bloques
# desde la RAM. La fracción deja espacio para la copia normalizada de X y un
# bloque en float32. Con la 2060 (6 GB, ~3.5 GB libres con ViT-g cargado) eso
# da ~0.9 GB; con una T4 (15 GB) cabe el vocabulario por dominio completo.
KMEANS_GPU_FRACTION = 0.25


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def key_hash(d: dict) -> str:
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).parent).decode().strip()
    except Exception:
        return "sin-git"


def gpu_name(device: str) -> str:
    """Nombre de la GPU para el CSV (los tiempos dependen de ella)."""
    return torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else ""


def resolve_device(cfg: ExperimentConfig) -> str:
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        log("AVISO: se pidió CUDA pero no hay GPU disponible, se usa CPU")
        return "cpu"
    return cfg.device


# --------------------------------------------------------------------------
# Vocabulario
# --------------------------------------------------------------------------
def plan_vocabularies(cfg: ExperimentConfig) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Decide qué imágenes forman cada vocabulario.

    Devuelve ({nombre_vocabulario: rutas}, {dataset_eval: nombre_vocabulario}).
    Con mode=domain hay un solo vocabulario para todos. Si falta un dataset del
    dominio (p. ej. 17 Places) y fallback=map, se usa el de cada dataset y se
    avisa, porque eso cambia el experimento (decisión D5).
    """
    if cfg.vocab.mode == "domain":
        try:
            paths = []
            for name in cfg.vocab.datasets:
                imgs = vocabulary_images(name, cfg.data_root)
                log(f"Vocabulario por dominio: {name} aporta {len(imgs)} imágenes")
                paths += imgs
            vname = "domain(" + "+".join(cfg.vocab.datasets) + ")"
            return {vname: paths}, {d: vname for d in cfg.datasets}
        except FileNotFoundError as e:
            if cfg.vocab.fallback != "map":
                raise
            log(f"AVISO: {e}. Se usa vocabulario por mapa (D5-A) en vez de por dominio.")
    plans, mapping = {}, {}
    for d in cfg.datasets:
        vname = f"map({d})"
        plans[vname] = load_dataset(d, cfg.data_root).db_paths
        mapping[d] = vname
    return plans, mapping


@torch.no_grad()
def collect_patches(ext, paths: list[str], resize: Resize, fkeys: list[FacetKey], cfg: ExperimentConfig,
                    device: str) -> dict[FacetKey, torch.Tensor]:
    """Parches normalizados de todas las imágenes, por faceta: {FacetKey: [N, D] float16 en CPU}.

    Cada faceta tiene su propio generador para la submuestra, así que los
    parches elegidos no dependen de qué otras facetas se extraen en la misma
    pasada (ver vocab.facets_per_pass).
    """
    gens = {k: torch.Generator().manual_seed(cfg.kmeans.seed + zlib.crc32(str(k).encode())) for k in fkeys}
    acc: dict[FacetKey, list[torch.Tensor]] = {k: [] for k in fkeys}
    n_done = 0
    for x, _ in iter_batches(paths, resize, cfg.batch_size, cfg.num_workers):
        out = ext(x.to(device, ext.dtype))
        for k in fkeys:
            f = l2n(out[k])                                     # [B, P, D]
            m = cfg.vocab.max_patches_per_image
            if m is not None and m < f.shape[1]:
                sel = torch.randperm(f.shape[1], generator=gens[k])[:m].to(f.device)
                f = f[:, sel]
            acc[k].append(f.reshape(-1, f.shape[-1]).half().cpu())
        n_done += x.shape[0]
        if n_done % 200 < x.shape[0]:
            log(f"  vocabulario: {n_done}/{len(paths)} imágenes")
    # Se concatena una faceta a la vez y se suelta su lista, para que el pico
    # de RAM sea el total más una faceta y no el doble del total.
    return {k: torch.cat(acc.pop(k)) for k in list(acc)}


def build_vocabularies(ext, cfg, device, fkeys, plans) -> dict:
    """Centros por (vocabulario, faceta, K), desde la caché o con k-means."""
    centers = {}
    resize = Resize(cfg.vocab.resize)
    for vname, paths in plans.items():
        todo = []
        for fk in fkeys:
            for K in cfg.num_clusters:
                ck = center_key(cfg, vname, len(paths), fk, K)
                f = Path(cfg.cache_dir) / "vocab" / f"{ck}.pt"
                if f.exists():
                    centers[(vname, fk, K)] = torch.load(f)
                else:
                    todo.append((fk, K, f))
        if not todo:
            log(f"Vocabulario {vname}: todos los centros vienen de la caché")
            continue
        need = sorted({fk for fk, _, _ in todo}, key=lambda k: (k.layer, k.facet))
        # Los parches de cada faceta pesan N_imgs x P x D en float16 (~1-2 GB con
        # ViT-g). Con poca RAM (Colab gratis tiene 12.7 GB) se extraen de a
        # `facets_per_pass` facetas por pasada: más pasadas por las imágenes,
        # mismos centros.
        step = cfg.vocab.facets_per_pass or len(need)
        for g in range(0, len(need), step):
            group = need[g:g + step]
            log(f"Vocabulario {vname}: extrayendo {len(paths)} imágenes a {cfg.vocab.resize} "
                f"para {[str(k) for k in group]}")
            t0 = time.time()
            feats = collect_patches(ext, paths, resize, group, cfg, device)
            log(f"  extracción lista en {time.time() - t0:.0f} s")
            _fit_group(feats, [t for t in todo if t[0] in group], cfg, device, vname, centers)
            del feats
    return centers


def _fit_group(feats, todo, cfg, device, vname, centers):
    """Ajusta y guarda los centros de las (faceta, K) cuyos parches están en feats."""
    for fk, K, f in todo:
        X = feats[fk]
        if device.startswith("cuda"):
            free, _ = torch.cuda.mem_get_info(torch.device(device))
            if X.numel() * X.element_size() < KMEANS_GPU_FRACTION * free:
                X = X.to(device)
        t0 = time.time()
        res = spherical_kmeans(X, K, n_init=cfg.kmeans.n_init, max_iter=cfg.kmeans.max_iter,
                               tol=cfg.kmeans.tol, seed=cfg.kmeans.seed, device=device, verbose=True)
        log(f"  k-means {fk} K={K} sobre {X.shape[0]} parches: {time.time() - t0:.0f} s")
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res.centers, f)
        centers[(vname, fk, K)] = res.centers


def center_key(cfg, vname, n_imgs, fk, K) -> str:
    return key_hash({"model": cfg.model, "commit": DINOV2_COMMIT, "pretrained": cfg.pretrained,
                     "vocab": vname, "n_imgs": n_imgs, "resize": cfg.vocab.resize,
                     "max_pp": cfg.vocab.max_patches_per_image, "fk": str(fk), "K": K,
                     "kmeans": asdict(cfg.kmeans), "fp16": cfg.fp16})


# --------------------------------------------------------------------------
# Descriptores
# --------------------------------------------------------------------------
def descriptor_specs(cfg: ExperimentConfig, fkeys: list[FacetKey]) -> list[tuple]:
    """Lista de (agregación, faceta, K) a calcular para cada imagen."""
    specs = []
    for agg in cfg.aggregations:
        if agg == "vlad":
            specs += [("vlad", fk, K) for fk in fkeys for K in cfg.num_clusters]
        elif agg == "gem":
            specs += [("gem", fk, None) for fk in fkeys]
        elif agg == "cls":
            specs.append(("cls", None, None))
        else:
            raise ValueError(f"Agregación desconocida: {agg}")
    return specs


@torch.no_grad()
def describe(ext, paths, resize, specs, centers_for, cfg, device):
    """Calcula todos los descriptores pedidos en una sola pasada por las imágenes.

    centers_for(fk, K) devuelve los centros del vocabulario de este dataset.
    Devuelve ({spec: [N, F] float32 en CPU}, estadísticas de tiempo y memoria).
    Los descriptores se guardan en float32 para que la precisión de
    almacenamiento no sea otra fuente de diferencia con el paper.
    """
    out_desc: dict = {}
    t_fwd, n_seen = 0.0, 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for x, idx in iter_batches(paths, resize, cfg.batch_size, cfg.num_workers):
        x = x.to(device, ext.dtype)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        feats = ext(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t_fwd += time.time() - t0
        for spec in specs:
            agg, fk, K = spec
            if agg == "vlad":
                d = vlad(feats[fk], centers_for(fk, K).to(device), cfg.vlad.intra_norm, cfg.vlad.power_norm)
            elif agg == "gem":
                d = gem(feats[fk])
            else:
                d = l2n(feats["cls"])
            if spec not in out_desc:
                out_desc[spec] = torch.zeros(len(paths), d.shape[1], dtype=torch.float32)
            out_desc[spec][idx] = d.float().cpu()
        n_seen += x.shape[0]
        if n_seen % 200 < x.shape[0]:
            log(f"  descriptores: {n_seen}/{len(paths)} imágenes")
    stats = {"ms_por_imagen": 1000.0 * t_fwd / max(n_seen, 1),
             "mem_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0,
             "pixeles_ultima_imagen": list(x.shape[-2:])}
    return out_desc, stats


def ranking_tag(model: str, spec: tuple) -> str:
    """Nombre corto del método para el archivo de ranking, p. ej. vitg14_vlad_L31-value_K128."""
    agg, fk, K = spec
    parts = [model.replace("dinov2_", ""), agg] + ([str(fk)] if fk else []) + ([f"K{K}"] if K else [])
    return "_".join(parts)


def desc_key(cfg, ds_name, n_imgs, spec, vname, n_vocab) -> str:
    agg, fk, K = spec
    return key_hash({"model": cfg.model, "commit": DINOV2_COMMIT, "pretrained": cfg.pretrained,
                     "dataset": ds_name, "n_imgs": n_imgs, "resize": cfg.eval_resize.get(ds_name, "native"),
                     "agg": agg, "fk": str(fk), "K": K, "fp16": cfg.fp16,
                     "vocab": center_key(cfg, vname, n_vocab, fk, K) if agg == "vlad" else None,
                     "vlad": asdict(cfg.vlad) if agg == "vlad" else None})


# --------------------------------------------------------------------------
# Experimento completo
# --------------------------------------------------------------------------
def run(cfg: ExperimentConfig) -> list[dict]:
    log(f"=== {cfg.name} ===")
    device = resolve_device(cfg)
    fkeys = [FacetKey(l, f) for l in cfg.layers for f in cfg.facets]
    specs = descriptor_specs(cfg, fkeys)
    need_cls = any(s[0] == "cls" for s in specs)
    ext = build_extractor(cfg.model, fkeys, need_cls, device, cfg.fp16, cfg.dinov2_repo, cfg.pretrained)
    log(f"Modelo {cfg.model} con {len(ext.blocks)} bloques en {device} ({ext.dtype})")

    plans, vocab_of = plan_vocabularies(cfg)
    vlad_needed = any(s[0] == "vlad" for s in specs)
    centers = build_vocabularies(ext, cfg, device, fkeys, plans) if vlad_needed else {}
    n_vocab_imgs = {v: len(p) for v, p in plans.items()}

    rows = []
    for ds_name in cfg.datasets:
        ds = load_dataset(ds_name, cfg.data_root)
        log(ds.summary())
        vname = vocab_of[ds_name]
        paths = ds.db_paths + ds.q_paths
        keys = {s: desc_key(cfg, ds_name, len(paths), s, vname, n_vocab_imgs[vname]) for s in specs}
        stats_file = Path(cfg.cache_dir) / "desc" / f"{key_hash(sorted(keys.values()))}.json"
        files = {s: Path(cfg.cache_dir) / "desc" / f"{k}.pt" for s, k in keys.items()}
        if all(f.exists() for f in files.values()) and stats_file.exists():
            log(f"{ds_name}: descriptores desde la caché")
            descs = {s: torch.load(f) for s, f in files.items()}
            stats = json.loads(stats_file.read_text())
        else:
            resize = Resize(cfg.eval_resize.get(ds_name, "native"))
            log(f"{ds_name}: extrayendo {len(paths)} imágenes ({resize.spec})")
            t0 = time.time()
            descs, stats = describe(ext, paths, resize, specs,
                                    lambda fk, K: centers[(vname, fk, K)], cfg, device)
            stats["segundos_extraccion"] = time.time() - t0
            for s, f in files.items():
                f.parent.mkdir(parents=True, exist_ok=True)
                torch.save(descs[s], f)
            stats_file.write_text(json.dumps(stats))
        for spec, M in descs.items():
            agg, fk, K = spec
            idx, sim = topk(M[: ds.n_db], M[ds.n_db:], max(max(cfg.recall_at), cfg.save_topk), device=device)
            rec = recall_at(idx, ds.positives, cfg.recall_at)
            if cfg.save_topk:
                save_ranking(cfg.rankings_dir, ds_name, ranking_tag(cfg.model, spec),
                             idx[:, :cfg.save_topk], sim[:, :cfg.save_topk], ds.db_paths, ds.q_paths)
            row = {"fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "experimento": cfg.name, "dataset": ds_name,
                   "modelo": cfg.model, "agregacion": agg,
                   "capa": fk.layer if fk else "", "faceta": fk.facet if fk else "",
                   "K": K or "", "vocabulario": vname if agg == "vlad" else "",
                   "imgs_vocabulario": n_vocab_imgs[vname] if agg == "vlad" else "",
                   "resize_eval": cfg.eval_resize.get(ds_name, "native"),
                   "resize_vocab": cfg.vocab.resize if agg == "vlad" else "",
                   "intra_norm": cfg.vlad.intra_norm if agg == "vlad" else "",
                   "power_norm": cfg.vlad.power_norm if agg == "vlad" else "",
                   "dim": M.shape[1], "n_base": ds.n_db, "n_consultas": ds.n_q,
                   **{f"R@{n}": round(rec[n], 2) for n in cfg.recall_at},
                   "ms_por_imagen": round(stats["ms_por_imagen"], 1),
                   "mem_gpu_gb": round(stats["mem_gpu_gb"], 2),
                   "dispositivo": device, "gpu": gpu_name(device),
                   "fp16": cfg.fp16 and device.startswith("cuda"),
                   "commit": git_commit()}
            rows.append(row)
            log(f"  {agg:4s} {str(fk or ''):10s} K={K or '-':>3}  " +
                "  ".join(f"R@{n}={rec[n]:.1f}" for n in cfg.recall_at))
    append_csv(cfg.results_csv, rows)
    log(f"Resultados agregados a {cfg.results_csv}")
    del ext
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return rows


def append_csv(path: str, rows: list[dict]):
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    if p.exists():
        with p.open() as f:
            header = next(csv.reader(f), None)
        if header and header != cols:
            # Columnas nuevas (otro recall_at, por ejemplo): se escribe a un archivo aparte.
            p = p.with_name(p.stem + f"_{key_hash(cols)[:6]}" + p.suffix)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AnyLoc desde cero: corre un experimento de un YAML")
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR",
                    help="cambia un valor de la configuración, p. ej. --set device=cpu")
    args = ap.parse_args(argv)
    for cfg in load_configs(args.config, args.set):
        run(cfg)


if __name__ == "__main__":
    sys.exit(main())
