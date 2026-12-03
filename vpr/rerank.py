"""Re-ranking por verificación geométrica de los primeros candidatos.

Un descriptor global (AnyLoc, CLS, BoVW, VLAD-SIFT) ordena la base por
parecido general, pero dos lugares distintos pueden verse parecidos
(aliasing perceptual). La verificación geométrica revisa cada uno de los N
primeros candidatos (N = 10, como pide la ficha):
1. busca calces entre los puntos locales de la consulta y del candidato,
2. ajusta con RANSAC una transformación que explique la mayor cantidad de
   calces y cuenta cuántos la cumplen (inliers),
3. reordena los N candidatos por número de inliers. Los empates se deciden
   por la similitud del descriptor global, así que un candidato sin calces
   no sube. Con min_inliers > 0, un candidato con menos inliers que ese
   umbral cuenta como 0: si ningún candidato lo alcanza, queda el orden del
   descriptor global. Sirve cuando la verificación no es confiable (por
   ejemplo SIFT entre día y noche en Gardens, donde el lugar correcto tiene
   ~3 inliers), y porque la matriz fundamental se ajusta con 7 u 8 calces
   cualesquiera, así que con pocos calces siempre da ~8 inliers.
Un lugar correcto tiene muchos calces que respetan una misma geometría; uno
equivocado tiene pocos y desordenados.

Hay dos modelos geométricos:
- "semejanza": el RANSAC de la Tarea 2. Cada hipótesis sale de un solo calce
  SIFT, usando la escala y la orientación de sus dos puntos (genTransform), y
  el consenso es el número de calces cuyo punto proyectado cae a menos de un
  umbral (computeConsensus). Aquí está vectorizado con numpy: las 100
  hipótesis se evalúan de una vez sobre todos los calces, con el mismo
  resultado que los loops de la tarea. Solo sirve con SIFT, porque XFeat no
  entrega escala ni orientación.
- "fundamental": matriz fundamental con MAGSAC++ de OpenCV (Barath et al.,
  CVPR 2020), una variante de RANSAC. No supone que la escena sea plana ni
  que el punto de vista cambie poco, así que es el modelo correcto para dos
  fotos de un mismo lugar tomadas desde posiciones distintas.

Uso:
    python -m vpr.rerank configs/e11_rerank.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import yaml

from .config import _from_dict, _set_dotted
from .data import Resize, load_dataset
from .local import LocalFeatures, extract_all, root_sift
from .retrieval import load_ranking, ranking_file, recall_at
from .run import append_csv, git_commit, log

VERIFIERS = ("sift-semejanza", "sift-fundamental", "xfeat-fundamental")


@dataclass
class RerankParams:
    ratio: float = 0.75            # prueba de razón de Lowe, el mismo valor de filterMatches en la Tarea 2
    xfeat_min_sim: float = 0.82    # coseno mínimo de un calce XFeat, el valor por defecto de XFeat.match
    sim_tries: int = 100           # hipótesis del RANSAC de semejanza, como en la Tarea 2
    sim_thresh_px: float = 30.0    # error máximo de posición de un inlier en el RANSAC de semejanza
    fund_thresh_px: float = 3.0    # umbral de MAGSAC++ para la matriz fundamental
    fund_max_iters: int = 2000
    seed: int = 0


# --------------------------------------------------------------------------
# Calces
# --------------------------------------------------------------------------
def match_ratio(desc_q: np.ndarray, desc_db: np.ndarray, ratio: float) -> np.ndarray:
    """Calces con prueba de razón: [M, 2] con (índice en q, índice en db).

    desc_q, desc_db: RootSIFT en float32 (ver matching_descriptors).
    Para cada punto de la consulta se buscan sus dos vecinos más cercanos en
    el candidato y se acepta el primero solo si está claramente más cerca que
    el segundo. Es el filterMatches de la Tarea 2.
    """
    if len(desc_q) < 2 or len(desc_db) < 2:
        return np.zeros((0, 2), np.int64)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_q, desc_db, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in (p for p in knn if len(p) == 2)
            if m.distance < ratio * n.distance]
    return np.array(good, np.int64).reshape(-1, 2)


def match_mutual(desc_q: np.ndarray, desc_db: np.ndarray, min_sim: float) -> np.ndarray:
    """Calces por vecino mutuo con coseno mínimo, como XFeat.match: [M, 2]."""
    if len(desc_q) == 0 or len(desc_db) == 0:
        return np.zeros((0, 2), np.int64)
    S = torch.from_numpy(desc_q) @ torch.from_numpy(desc_db).T
    best_db = S.argmax(dim=1)
    best_q = S.argmax(dim=0)
    iq = torch.arange(len(desc_q))
    keep = (best_q[best_db] == iq) & (S[iq, best_db] > min_sim)
    return torch.stack([iq[keep], best_db[keep]], dim=1).numpy()


# --------------------------------------------------------------------------
# Modelos geométricos
# --------------------------------------------------------------------------
def ransac_similarity(fq: LocalFeatures, fdb: LocalFeatures, m: np.ndarray, tries: int,
                      thresh: float, rng: np.random.Generator) -> np.ndarray:
    """RANSAC de la Tarea 2 vectorizado. Devuelve la máscara de inliers [M] del mejor intento.

    Igual que genTransform: la hipótesis lleva el punto del candidato (la
    "referencia") al de la consulta (la "prueba") con
        e = tamaño_q / tamaño_db,  theta = ángulo_q - ángulo_db,
        t = p_q - e R(theta) p_db,
    y como computeConsensus, un calce es inlier si e R p_db + t queda a menos
    de `thresh` píxeles de p_q.
    """
    M = len(m)
    if M == 0:
        return np.zeros(0, bool)
    pq, pd = fq.xy[m[:, 0]].astype(np.float64), fdb.xy[m[:, 1]].astype(np.float64)
    h = rng.integers(M, size=tries)                                   # un calce al azar por intento
    e = fq.size[m[h, 0]] / np.maximum(fdb.size[m[h, 1]], 1e-6)
    th = np.radians(fq.angle[m[h, 0]] - fdb.angle[m[h, 1]])
    c, s = e * np.cos(th), e * np.sin(th)                             # [T]
    tx = pq[h, 0] - (c * pd[h, 0] - s * pd[h, 1])
    ty = pq[h, 1] - (s * pd[h, 0] + c * pd[h, 1])
    px = c[:, None] * pd[None, :, 0] - s[:, None] * pd[None, :, 1] + tx[:, None]   # [T, M]
    py = s[:, None] * pd[None, :, 0] + c[:, None] * pd[None, :, 1] + ty[:, None]
    inl = np.hypot(px - pq[None, :, 0], py - pq[None, :, 1]) < thresh
    return inl[inl.sum(axis=1).argmax()]


def ransac_fundamental(fq: LocalFeatures, fdb: LocalFeatures, m: np.ndarray, thresh: float,
                       max_iters: int) -> np.ndarray:
    """Inliers de una matriz fundamental ajustada con MAGSAC++. Necesita al menos 8 calces."""
    if len(m) < 8:
        return np.zeros(len(m), bool)
    try:
        _, mask = cv2.findFundamentalMat(fq.xy[m[:, 0]], fdb.xy[m[:, 1]], cv2.USAC_MAGSAC,
                                         thresh, 0.999, max_iters)
    except cv2.error:
        # Calces degenerados (p. ej. todos sobre una recta) no definen una
        # fundamental y OpenCV lanza un error en vez de devolver una máscara vacía.
        mask = None
    return np.zeros(len(m), bool) if mask is None else mask.ravel().astype(bool)


def matching_descriptors(feats: Sequence[LocalFeatures], local: str) -> list[np.ndarray]:
    """Descriptores listos para calzar, en float32: RootSIFT para SIFT, tal cual para XFeat.

    Se calculan una vez por imagen y no una vez por par.
    """
    return [root_sift(f.desc) if local == "sift" else f.desc.astype(np.float32) for f in feats]


def verify(fq: LocalFeatures, fdb: LocalFeatures, verifier: str, p: RerankParams,
           rng: np.random.Generator, dq: np.ndarray | None = None,
           ddb: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """Número de inliers entre una consulta y un candidato, y los calces inliers [I, 2].

    dq y ddb son los descriptores de matching_descriptors; si no se pasan se calculan aquí.
    """
    local, model = verifier.split("-")
    if dq is None:
        dq, ddb = matching_descriptors([fq, fdb], local)
    m = match_ratio(dq, ddb, p.ratio) if local == "sift" else match_mutual(dq, ddb, p.xfeat_min_sim)
    if model == "semejanza":
        if local != "sift":
            raise ValueError("El RANSAC de semejanza necesita escala y orientación (solo SIFT)")
        mask = ransac_similarity(fq, fdb, m, p.sim_tries, p.sim_thresh_px, rng)
    else:
        mask = ransac_fundamental(fq, fdb, m, p.fund_thresh_px, p.fund_max_iters)
    return int(mask.sum()), m[mask]


def reorder(idx: np.ndarray, sim: np.ndarray, inliers: np.ndarray, min_inliers: int = 0) -> np.ndarray:
    """Reordena los candidatos de cada consulta por inliers y, en empate, por similitud.

    idx, sim, inliers: [N_q, N]. Devuelve los índices de la base reordenados [N_q, N].
    Los candidatos con menos de min_inliers inliers cuentan como 0.
    """
    inliers = np.where(inliers >= min_inliers, inliers, 0)
    order = np.lexsort((-sim, -inliers), axis=1)        # la última clave manda: inliers
    return np.take_along_axis(idx, order, axis=1)


# --------------------------------------------------------------------------
# Verificación de muchos pares en paralelo
# --------------------------------------------------------------------------
def verify_pairs(pairs: Sequence[tuple[int, int]], q_feats, db_feats, verifier: str,
                 params: RerankParams, workers: int = 1) -> np.ndarray:
    """Inliers de cada par (consulta, base).

    Se reparte entre hilos y no entre procesos: OpenCV y las operaciones
    grandes de numpy y torch sueltan el GIL, así que los hilos sí corren en
    paralelo, comparten las características sin copiarlas y no tienen el
    bloqueo que aparece al hacer fork de un proceso que ya tiene hilos.
    Cada par usa una semilla propia, así que el resultado no depende del
    orden ni del número de hilos.
    """
    from concurrent.futures import ThreadPoolExecutor
    local = verifier.split("-")[0]
    dq, ddb = matching_descriptors(q_feats, local), matching_descriptors(db_feats, local)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    def one(pair):
        qi, di = pair
        rng = np.random.default_rng((params.seed, qi, di))
        return verify(q_feats[qi], db_feats[di], verifier, params, rng, dq[qi], ddb[di])[0]

    with ThreadPoolExecutor(max(workers, 1)) as ex:
        return np.array(list(ex.map(one, pairs, chunksize=32)), np.int32)


# --------------------------------------------------------------------------
# Experimento
# --------------------------------------------------------------------------
@dataclass
class RerankConfig:
    name: str = "e11_rerank"
    data_root: str = "data"
    datasets: list[str] = field(default_factory=lambda: ["gardens", "baidu"])
    eval_resize: dict[str, str] = field(default_factory=lambda: {"gardens": "native", "baidu": "480x640"})
    rankings: list[str] = field(default_factory=lambda: [
        "vitg14_vlad_L31-value_K128", "vitg14_vlad_L35-value_K32", "vitg14_vlad_L31-value_K32",
        "vitg14_cls", "sift_bovw_K1024", "sift_vlad_K64"])
    verifiers: list[str] = field(default_factory=lambda: list(VERIFIERS))
    top_n: int = 10
    min_inliers: list[int] = field(default_factory=lambda: [0])   # un resultado por umbral (ver reorder)
    max_kp: int = 2000
    params: RerankParams = field(default_factory=RerankParams)
    recall_at: list[int] = field(default_factory=lambda: [1, 5, 10])
    workers: int = 8
    cache_dir: str = "cache"
    rankings_dir: str = "results/rankings"
    results_csv: str = "results/rerank.csv"
    figures_dir: str = "results/figuras_rerank"
    n_figures: int = 3                     # consultas de ejemplo por dataset y verificación


def load_rerank_config(path: str | Path, overrides: list[str] | None = None) -> RerankConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for ov in overrides or []:
        key, _, value = ov.partition("=")
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    return _from_dict(RerankConfig, copy.deepcopy(raw))


def run(cfg: RerankConfig) -> list[dict]:
    from .viz import save_rerank_figure
    log(f"=== {cfg.name} ===")
    rows = []
    for ds_name in cfg.datasets:
        ds = load_dataset(ds_name, cfg.data_root)
        log(ds.summary())
        rankings = {}
        for tag in cfg.rankings:
            f = ranking_file(cfg.rankings_dir, ds_name, tag)
            if not f.exists():
                log(f"  AVISO: falta {f}, se omite {tag}")
                continue
            r = load_ranking(f)
            if list(r["q_paths"]) != ds.q_paths or list(r["db_paths"]) != ds.db_paths:
                raise ValueError(f"{f} no corresponde a las imágenes actuales de {ds_name}")
            rankings[tag] = (r["idx"][:, :cfg.top_n], r["sim"][:, :cfg.top_n])
        if not rankings:
            continue
        resize = Resize(cfg.eval_resize.get(ds_name, "native"))
        # Todos los pares (consulta, candidato) de todos los métodos, sin repetir:
        # los métodos comparten muchos candidatos y cada par se verifica una vez.
        pairs = sorted({(qi, int(di)) for idx, _ in rankings.values()
                        for qi, row in enumerate(idx) for di in row})
        for verifier in cfg.verifiers:
            kind = verifier.split("-")[0]
            feats = extract_all(ds.db_paths + ds.q_paths, kind, resize, cfg.max_kp, cfg.cache_dir, log=log)
            db_f, q_f = feats[: ds.n_db], feats[ds.n_db:]
            cache = Path(cfg.cache_dir) / "rerank" / f"{ds_name}_{verifier}_{_params_key(cfg)}.npz"
            done = _load_pairs(cache)
            todo = [p for p in pairs if p not in done]
            if todo:
                log(f"  {verifier}: verificando {len(todo)} pares ({len(pairs) - len(todo)} desde la caché)")
                t0 = time.time()
                inl = verify_pairs(todo, q_f, db_f, verifier, cfg.params, cfg.workers)
                ms_pair = 1000.0 * (time.time() - t0) * max(cfg.workers, 1) / len(todo)
                done.update(zip(todo, inl.tolist()))
                _save_pairs(cache, done, ms_pair)
            ms_pair = _load_ms(cache)
            for tag, (idx, sim) in rankings.items():
                inliers = np.array([[done[(qi, int(d))] for d in row] for qi, row in enumerate(idx)])
                before = recall_at(idx, ds.positives, cfg.recall_at)
                for tau in cfg.min_inliers:
                    new_idx = reorder(idx, sim, inliers, tau)
                    after = recall_at(new_idx, ds.positives, cfg.recall_at)
                    rows.append({"fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "experimento": cfg.name,
                                 "dataset": ds_name, "ranking": tag, "verificacion": verifier,
                                 "top_n": cfg.top_n, "min_inliers": tau,
                                 **{f"R@{n}_antes": round(before[n], 2) for n in cfg.recall_at},
                                 **{f"R@{n}": round(after[n], 2) for n in cfg.recall_at},
                                 # inliers del primer candidato del descriptor global (antes de reordenar)
                                 "inliers_mediana_top1_antes": int(np.median(inliers[:, 0])),
                                 "ms_por_consulta_1_nucleo": round(ms_pair * cfg.top_n, 1),
                                 "params": _params_key(cfg), "commit": git_commit()})
                    log(f"  {tag:28s} {verifier:18s} min {tau:<3d} R@1 {before[1]:.1f} -> {after[1]:.1f}   "
                        f"R@5 {before[5]:.1f} -> {after[5]:.1f}")
                    if cfg.n_figures:
                        sub = verifier if tau == 0 else f"{verifier}_min{tau}"
                        save_rerank_figure(cfg, ds, tag, verifier, idx, new_idx, inliers, q_f, db_f, sub=sub)
    append_csv(cfg.results_csv, rows)
    log(f"Resultados en {cfg.results_csv}")
    return rows


def _params_key(cfg: RerankConfig) -> str:
    p = cfg.params
    return (f"kp{cfg.max_kp}_r{p.ratio}_x{p.xfeat_min_sim}_t{p.sim_tries}_s{p.sim_thresh_px}"
            f"_f{p.fund_thresh_px}_i{p.fund_max_iters}_seed{p.seed}")


def _load_pairs(f: Path) -> dict:
    if not f.exists():
        return {}
    z = np.load(f)
    return {(int(q), int(d)): int(n) for q, d, n in zip(z["q"], z["db"], z["inliers"])}


def _load_ms(f: Path) -> float:
    return float(np.load(f)["ms_por_par"]) if f.exists() else float("nan")


def _save_pairs(f: Path, done: dict, ms_pair: float):
    f.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(done.keys()), np.int32).reshape(-1, 2)
    np.savez(f, q=keys[:, 0], db=keys[:, 1], inliers=np.array(list(done.values()), np.int32),
             ms_por_par=ms_pair)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-ranking por verificación geométrica")
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR")
    args = ap.parse_args(argv)
    run(load_rerank_config(args.config, args.set))


if __name__ == "__main__":
    sys.exit(main())
