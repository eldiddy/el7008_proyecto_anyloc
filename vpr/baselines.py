"""Corre los baselines clásicos (BoVW-SIFT y VLAD-SIFT) y agrega sus filas al CSV.

Uso:
    python -m vpr.baselines configs/e10_baselines.yaml
    python -m vpr.baselines configs/e10_baselines.yaml --set datasets=[gardens]

Etapas, para cada dataset:
1. SIFT de base y consultas al mismo tamaño que usa AnyLoc (con caché, porque
   el re-ranking vuelve a usar estos puntos).
2. Vocabulario con k-means esférico sobre RootSIFT de la base del mismo
   dataset (vocabulario por mapa, igual que E1 a E4 sin 17 Places).
3. Descriptor global de cada imagen, búsqueda, Recall@N y ranking top-10.
Las filas tienen las mismas columnas que las de vpr/run.py, así que todo
queda en una sola tabla.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import yaml

from .config import KMeansConfig, VladConfig, _from_dict, _set_dotted
from .data import Resize, load_dataset
from .local import extract_all
from .bovw import bovw, fit_vocabulary, idf_weights, vlad_sift, word_counts
from .retrieval import recall_at, save_ranking, topk
from .run import append_csv, git_commit, log


@dataclass
class BaselineConfig:
    name: str = "e10_baselines"
    data_root: str = "data"
    datasets: list[str] = field(default_factory=lambda: ["gardens", "baidu"])
    eval_resize: dict[str, str] = field(default_factory=lambda: {"gardens": "native", "baidu": "480x640"})
    max_kp: int = 2000                    # puntos SIFT por imagen
    methods: list[str] = field(default_factory=lambda: ["bovw", "vlad"])
    bovw_words: list[int] = field(default_factory=lambda: [1024])
    vlad_clusters: list[int] = field(default_factory=lambda: [64])
    vocab_max_desc: int = 200_000         # descriptores de la base que entran al k-means
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)
    vlad: VladConfig = field(default_factory=VladConfig)
    recall_at: list[int] = field(default_factory=lambda: [1, 5, 10])
    save_topk: int = 10
    device: str = "cpu"
    cache_dir: str = "cache"
    results_csv: str = "results/resultados.csv"
    rankings_dir: str = "results/rankings"


def load_baseline_config(path: str | Path, overrides: list[str] | None = None) -> BaselineConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for ov in overrides or []:
        key, _, value = ov.partition("=")
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    return _from_dict(BaselineConfig, copy.deepcopy(raw))


def run(cfg: BaselineConfig) -> list[dict]:
    log(f"=== {cfg.name} ===")
    device = cfg.device if (not cfg.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    rows = []
    for ds_name in cfg.datasets:
        ds = load_dataset(ds_name, cfg.data_root)
        log(ds.summary())
        resize = Resize(cfg.eval_resize.get(ds_name, "native"))
        t0 = time.time()
        feats = extract_all(ds.db_paths + ds.q_paths, "sift", resize, cfg.max_kp, cfg.cache_dir, log=log)
        ms_sift = 1000.0 * (time.time() - t0) / len(feats)
        db, q = feats[: ds.n_db], feats[ds.n_db:]
        log(f"  SIFT: {sum(len(f) for f in feats) / len(feats):.0f} puntos por imagen en promedio")

        variants = [("bovw", K) for K in cfg.bovw_words if "bovw" in cfg.methods] + \
                   [("vlad", K) for K in cfg.vlad_clusters if "vlad" in cfg.methods]
        for agg, K in variants:
            t0 = time.time()
            centers = _vocabulary(cfg, ds_name, db, K, device)
            t_vocab = time.time() - t0
            t0 = time.time()
            if agg == "bovw":
                db_counts = word_counts(db, centers, device)
                idf = idf_weights(db_counts)
                M_db = bovw(db_counts, idf)
                M_q = bovw(word_counts(q, centers, device), idf)
            else:
                M_db = vlad_sift(db, centers, cfg.vlad.intra_norm, cfg.vlad.power_norm, device)
                M_q = vlad_sift(q, centers, cfg.vlad.intra_norm, cfg.vlad.power_norm, device)
            ms_agg = 1000.0 * (time.time() - t0) / len(feats)
            idx, sim = topk(M_db, M_q, max(max(cfg.recall_at), cfg.save_topk), device=device)
            rec = recall_at(idx, ds.positives, cfg.recall_at)
            tag = f"sift_{agg}_K{K}"
            if cfg.save_topk:
                save_ranking(cfg.rankings_dir, ds_name, tag, idx[:, :cfg.save_topk], sim[:, :cfg.save_topk],
                             ds.db_paths, ds.q_paths)
            rows.append({"fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "experimento": cfg.name,
                         "dataset": ds_name, "modelo": "sift", "agregacion": agg, "capa": "", "faceta": "",
                         "K": K, "vocabulario": f"map({ds_name})", "imgs_vocabulario": ds.n_db,
                         "resize_eval": resize.spec, "resize_vocab": resize.spec,
                         "intra_norm": cfg.vlad.intra_norm if agg == "vlad" else "",
                         "power_norm": cfg.vlad.power_norm if agg == "vlad" else "",
                         "dim": M_db.shape[1], "n_base": ds.n_db, "n_consultas": ds.n_q,
                         **{f"R@{n}": round(rec[n], 2) for n in cfg.recall_at},
                         "ms_por_imagen": round(ms_sift + ms_agg, 1), "mem_gpu_gb": 0.0,
                         "dispositivo": device, "gpu": "", "fp16": False, "commit": git_commit()})
            log(f"  {tag}: vocabulario {t_vocab:.0f} s, " +
                "  ".join(f"R@{n}={rec[n]:.1f}" for n in cfg.recall_at))
    append_csv(cfg.results_csv, rows)
    log(f"Resultados agregados a {cfg.results_csv}")
    return rows


def _vocabulary(cfg: BaselineConfig, ds_name: str, db_feats, K: int, device: str) -> torch.Tensor:
    """Centros del vocabulario SIFT de un dataset, desde la caché si ya existen."""
    f = Path(cfg.cache_dir) / "vocab_sift" / (f"{ds_name}_K{K}_n{len(db_feats)}_kp{cfg.max_kp}_"
                                              f"d{cfg.vocab_max_desc}_s{cfg.kmeans.seed}.pt")
    if f.exists():
        return torch.load(f)
    centers = fit_vocabulary(db_feats, K, cfg.vocab_max_desc, cfg.kmeans.n_init, cfg.kmeans.max_iter,
                             cfg.kmeans.tol, cfg.kmeans.seed, device)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(centers, f)
    return centers


def main(argv=None):
    ap = argparse.ArgumentParser(description="Baselines BoVW-SIFT y VLAD-SIFT")
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR")
    args = ap.parse_args(argv)
    run(load_baseline_config(args.config, args.set))


if __name__ == "__main__":
    sys.exit(main())
