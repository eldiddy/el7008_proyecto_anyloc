"""Localización en línea contra un mapa construido de antemano.

Un mapa es la base de un recorrido ya procesada: el descriptor global de cada
imagen, los vocabularios con que se calcularon, los puntos locales para el
re-ranking y la posición donde se tomó cada imagen. Se arma una vez (en el PC
con GPU) y el nodo de ROS 2 lo carga al partir, así que en el robot solo se
procesa la imagen nueva:

    imagen ─► descriptor global ─► 10 más parecidas del mapa ─► verificación
              geométrica ─► mejor candidato y su posición

Este módulo no depende de ROS. El nodo de ros2/vpr_ros solo convierte
mensajes y llama a Localizer.localize, así que todo se prueba en CPU sin ROS
(tests/test_localizer.py). Los descriptores del mapa salen de las mismas
funciones que los experimentos (run.build_vocabularies, run.describe,
bovw.py, rerank.verify), así que el nodo reproduce los números offline.

Uso:
    python -m vpr.localizer build --route data/campus_ruta --out maps/campus.pt
    python -m vpr.localizer build --route data/campus_ruta --out maps/campus.pt --set layer=35 --set num_clusters=32
    python -m vpr.localizer eval --map maps/campus.pt --route data/campus_ruta --method anyloc --verifier xfeat-fundamental
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from .backbone import FacetKey, build_extractor, l2n
from .bovw import bovw, fit_vocabulary, idf_weights, vlad_sift, word_counts
from .config import ExperimentConfig, KMeansConfig, VladConfig, VocabConfig, _from_dict, _set_dotted
from .data import Resize, load_route, preprocess
from .local import LocalFeatures, XFeat, extract_all, load_gray, sift
from .rerank import VERIFIERS, RerankParams, matching_descriptors, reorder, verify
from .retrieval import recall_at
from .vlad import vlad

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("anyloc", "cls", "vlad-sift", "bovw")
MAP_VERSION = 1


@dataclass
class MapConfig:
    """Qué se guarda en el mapa. Los valores por defecto son los del paper."""
    route: str = ""                       # carpeta de la ruta (db/ y db_poses.csv, formato de data.load_route)
    methods: list[str] = field(default_factory=lambda: list(METHODS))
    local: list[str] = field(default_factory=lambda: ["sift", "xfeat"])   # puntos para el re-ranking
    model: str = "dinov2_vitg14"
    dinov2_repo: str | None = "third_party/dinov2"
    pretrained: bool = True
    layer: int = 31
    facet: str = "value"
    num_clusters: int = 32                # K de AnyLoc
    sift_vlad_clusters: int = 64          # K de VLAD-SIFT (E10)
    bovw_words: int = 1024                # palabras de BoVW (E10)
    resize: str = "native"                # tamaño de las imágenes para describir y verificar
    vocab_resize: str = "320x320"         # tamaño para el vocabulario de AnyLoc, como el paper
    max_patches_per_image: int | None = None
    max_kp: int = 2000
    vocab_max_desc: int = 200_000
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)
    vlad: VladConfig = field(default_factory=VladConfig)
    batch_size: int = 4
    num_workers: int = 2
    device: str = "cuda"
    fp16: bool = True
    cache_dir: str = "cache"


def repo_path(p: str | None) -> str | None:
    """Una ruta relativa se busca primero desde la carpeta actual y después desde la raíz del repo.

    Los nodos de ROS 2 corren desde cualquier carpeta, y sin esto
    "third_party/dinov2" no se encontraría y DINOv2 se bajaría de GitHub.
    """
    if not p or Path(p).is_absolute() or Path(p).exists():
        return p
    return str(ROOT / p)


def _resolve_device(device: str) -> str:
    return "cpu" if device.startswith("cuda") and not torch.cuda.is_available() else device


def _experiment(cfg: MapConfig, aggs: list[str]) -> ExperimentConfig:
    """La configuración de experimento equivalente, para reusar run.build_vocabularies y run.describe."""
    return ExperimentConfig(name="mapa", model=cfg.model, dinov2_repo=repo_path(cfg.dinov2_repo),
                            pretrained=cfg.pretrained, layers=[cfg.layer], facets=[cfg.facet],
                            num_clusters=[cfg.num_clusters], aggregations=aggs,
                            vocab=VocabConfig(mode="map", resize=cfg.vocab_resize,
                                              max_patches_per_image=cfg.max_patches_per_image),
                            kmeans=cfg.kmeans, vlad=cfg.vlad, batch_size=cfg.batch_size,
                            num_workers=cfg.num_workers, device=cfg.device, fp16=cfg.fp16,
                            cache_dir=cfg.cache_dir)


# --------------------------------------------------------------------------
# Construcción del mapa
# --------------------------------------------------------------------------
def build_map(cfg: MapConfig, out: str | Path, log=print) -> dict:
    """Procesa la base de una ruta y guarda el mapa en `out` (un .pt)."""
    from .run import build_vocabularies, describe, git_commit
    unknown = set(cfg.methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Métodos desconocidos: {sorted(unknown)}")
    route = Path(cfg.route).resolve()
    ds = load_route(route, route.name)
    db_xy = _route_xy(route / "db_poses.csv")
    device = _resolve_device(cfg.device)
    resize = Resize(cfg.resize)
    m = {"version": MAP_VERSION, "config": asdict(cfg), "route": str(route),
         "db_names": [Path(p).name for p in ds.db_paths], "db_xy": db_xy,
         "global": {}, "centers": {}, "local": {}, "commit": git_commit()}
    log(f"Mapa de {route.name}: {ds.n_db} imágenes, métodos {cfg.methods}, re-ranking con {cfg.local}")

    dino = [a for a, name in (("vlad", "anyloc"), ("cls", "cls")) if name in cfg.methods]
    if dino:
        exp = _experiment(cfg, dino)
        exp.device = device
        fk = FacetKey(cfg.layer, cfg.facet)
        ext = build_extractor(cfg.model, [fk], "cls" in dino, device, cfg.fp16, exp.dinov2_repo, cfg.pretrained)
        vname = f"map({route.name})"
        centers = build_vocabularies(ext, exp, device, [fk], {vname: ds.db_paths}) if "vlad" in dino else {}
        specs = [("vlad", fk, cfg.num_clusters)] * ("vlad" in dino) + [("cls", None, None)] * ("cls" in dino)
        t0 = time.time()
        descs, stats = describe(ext, ds.db_paths, resize, specs, lambda f, K: centers[(vname, f, K)], exp, device)
        log(f"  DINOv2: {stats['ms_por_imagen']:.0f} ms por imagen, {time.time() - t0:.0f} s en total")
        for spec, M in descs.items():
            name = "anyloc" if spec[0] == "vlad" else "cls"
            m["global"][name] = M
        if "vlad" in dino:
            m["centers"]["anyloc"] = centers[(vname, fk, cfg.num_clusters)].float().cpu()
        del ext
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    kinds = sorted(set(cfg.local) | ({"sift"} if {"vlad-sift", "bovw"} & set(cfg.methods) else set()))
    feats = {k: extract_all(ds.db_paths, k, resize, cfg.max_kp, cfg.cache_dir, log=log) for k in kinds}
    for k in cfg.local:
        m["local"][k] = [vars(f) for f in feats[k]]
    if "vlad-sift" in cfg.methods:
        C = fit_vocabulary(feats["sift"], cfg.sift_vlad_clusters, cfg.vocab_max_desc, cfg.kmeans.n_init,
                           cfg.kmeans.max_iter, cfg.kmeans.tol, cfg.kmeans.seed, device)
        m["centers"]["vlad-sift"] = C.cpu()
        m["global"]["vlad-sift"] = vlad_sift(feats["sift"], C, cfg.vlad.intra_norm, cfg.vlad.power_norm, device)
    if "bovw" in cfg.methods:
        C = fit_vocabulary(feats["sift"], cfg.bovw_words, cfg.vocab_max_desc, cfg.kmeans.n_init,
                           cfg.kmeans.max_iter, cfg.kmeans.tol, cfg.kmeans.seed, device)
        counts = word_counts(feats["sift"], C, device)
        m["centers"]["bovw"] = C.cpu()
        m["idf"] = idf_weights(counts)
        m["global"]["bovw"] = bovw(counts, m["idf"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m, out)
    log(f"Mapa guardado en {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return m


def _route_xy(csv_file: Path) -> np.ndarray:
    from .data import _read_poses
    return _read_poses(csv_file)[1][:, :2].astype(np.float64)


# --------------------------------------------------------------------------
# Localización
# --------------------------------------------------------------------------
@dataclass
class Localization:
    """Resultado de una consulta. `candidates` va en el orden final (después del re-ranking)."""
    candidates: list[dict]
    ms: dict[str, float]
    method: str
    verifier: str
    best_matches_xy: tuple[np.ndarray, np.ndarray] | None = None   # puntos inliers (consulta, mapa) del mejor

    @property
    def best(self) -> dict:
        return self.candidates[0]

    def to_json(self) -> str:
        return json.dumps({"method": self.method, "verifier": self.verifier, "best": self.best,
                           "candidates": self.candidates, "ms": self.ms})


class Localizer:
    """Carga un mapa y ubica imágenes nuevas.

    method:   anyloc | cls | vlad-sift | bovw (tiene que estar en el mapa).
    verifier: none | sift-semejanza | sift-fundamental | xfeat-fundamental.
    """

    def __init__(self, map_file: str | Path, method: str = "anyloc", verifier: str = "xfeat-fundamental",
                 top_n: int = 10, device: str = "cuda", params: RerankParams | None = None,
                 route_dir: str | None = None, dinov2_repo: str | None = None, rerank_min_inliers: int = 0):
        self.map = torch.load(map_file, map_location="cpu", weights_only=False)
        if self.map.get("version") != MAP_VERSION:
            raise ValueError(f"{map_file}: versión de mapa {self.map.get('version')}, se esperaba {MAP_VERSION}")
        self.cfg = _from_dict(MapConfig, copy.deepcopy(self.map["config"]))
        self.rerank_min_inliers = rerank_min_inliers       # ver rerank.reorder
        if method not in self.map["global"]:
            raise ValueError(f"El mapa no trae el método {method}; trae {sorted(self.map['global'])}")
        if verifier != "none" and verifier not in VERIFIERS:
            raise ValueError(f"Verificación desconocida: {verifier}")
        self.local_kind = None if verifier == "none" else verifier.split("-")[0]
        if self.local_kind and self.local_kind not in self.map["local"]:
            raise ValueError(f"El mapa no trae puntos {self.local_kind} para el re-ranking")
        self.method, self.verifier, self.top_n = method, verifier, top_n
        self.params = params or RerankParams()
        self.device = _resolve_device(device)
        self.resize = Resize(self.cfg.resize)
        self.route = Path(route_dir or self.map["route"])
        self.db_names = self.map["db_names"]
        self.db_xy = self.map["db_xy"]
        self.db_global = torch.nn.functional.normalize(self.map["global"][method].float(), dim=1).to(self.device)

        self.ext = None
        if method in ("anyloc", "cls"):
            fk = FacetKey(self.cfg.layer, self.cfg.facet)
            self.fk = fk
            self.ext = build_extractor(self.cfg.model, [fk], method == "cls", self.device, self.cfg.fp16,
                                       repo_path(dinov2_repo or self.cfg.dinov2_repo), self.cfg.pretrained)
            if method == "anyloc":
                self.centers = self.map["centers"]["anyloc"].to(self.device)
        elif method in ("vlad-sift", "bovw"):
            self.centers = self.map["centers"][method]
        self.xfeat = XFeat(self.cfg.max_kp) if self.local_kind == "xfeat" else None
        if self.local_kind:
            self.db_feats = [LocalFeatures(**d) for d in self.map["local"][self.local_kind]]
            self.db_desc = matching_descriptors(self.db_feats, self.local_kind)

    def db_path(self, i: int) -> Path:
        return self.route / "db" / self.db_names[i]

    @torch.no_grad()
    def global_descriptor(self, rgb: np.ndarray, gray_sift: LocalFeatures | None) -> torch.Tensor:
        """Descriptor global [1, F] de una imagen RGB uint8."""
        if self.ext is not None:
            x = preprocess(rgb, self.resize)[None].to(self.device, self.ext.dtype)
            out = self.ext(x)
            if self.method == "anyloc":
                return vlad(out[self.fk], self.centers, self.cfg.vlad.intra_norm, self.cfg.vlad.power_norm)
            return l2n(out["cls"])
        if self.method == "vlad-sift":
            return vlad_sift([gray_sift], self.centers, self.cfg.vlad.intra_norm, self.cfg.vlad.power_norm)
        return bovw(word_counts([gray_sift], self.centers), self.map["idf"])

    def localize(self, rgb: np.ndarray, query_id: int = 0) -> Localization:
        """Ubica una imagen RGB uint8 [H, W, 3]. query_id solo fija la semilla del RANSAC de semejanza."""
        ms = {}
        t_all = time.perf_counter()
        gray = load_gray(rgb, self.resize)
        need_sift = self.method in ("vlad-sift", "bovw") or self.local_kind == "sift"
        t0 = time.perf_counter()
        fq_sift = sift(gray, self.cfg.max_kp) if need_sift else None
        ms["sift"] = 1000 * (time.perf_counter() - t0) if need_sift else 0.0

        t0 = time.perf_counter()
        g = self.global_descriptor(rgb, fq_sift).float().to(self.device)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms["global"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        s = (torch.nn.functional.normalize(g, dim=1) @ self.db_global.T)[0]
        sim, idx = s.topk(min(self.top_n, len(s)))
        sim, idx = sim.cpu().numpy(), idx.cpu().numpy()
        ms["search"] = 1000 * (time.perf_counter() - t0)

        inliers = np.zeros(len(idx), np.int64)
        matches = [None] * len(idx)
        t0 = time.perf_counter()
        if self.local_kind:
            fq = fq_sift if self.local_kind == "sift" else self.xfeat(gray)
            dq = matching_descriptors([fq], self.local_kind)[0]
            for j, d in enumerate(idx):
                rng = np.random.default_rng((self.params.seed, query_id, int(d)))
                inliers[j], m = verify(fq, self.db_feats[d], self.verifier, self.params, rng, dq, self.db_desc[d])
                matches[j] = (fq.xy[m[:, 0]], self.db_feats[d].xy[m[:, 1]])
        ms["verify"] = 1000 * (time.perf_counter() - t0)
        # mismo orden que E11: posiciones 0..N-1 reordenadas por inliers y similitud
        order = reorder(np.arange(len(idx))[None], sim[None], inliers[None], self.rerank_min_inliers)[0]
        ms["total"] = 1000 * (time.perf_counter() - t_all)

        cands = [{"rank": r + 1, "db_index": int(idx[j]), "image": self.db_names[idx[j]],
                  "x": float(self.db_xy[idx[j], 0]), "y": float(self.db_xy[idx[j], 1]),
                  "similarity": round(float(sim[j]), 4), "inliers": int(inliers[j]),
                  "rank_before": int(j + 1)} for r, j in enumerate(order)]
        return Localization(cands, {k: round(v, 1) for k, v in ms.items()}, self.method, self.verifier,
                            matches[order[0]])

    def debug_image(self, rgb: np.ndarray, loc: Localization, n_show: int = 5, h: int = 160,
                    ok: list[bool] | None = None) -> np.ndarray:
        """Imagen BGR con la consulta, los primeros candidatos y las líneas de inliers del mejor.

        ok marca cada candidato como correcto (marco verde) o no (rojo) cuando se
        conoce la posición real de la consulta; sin ok los marcos van en gris.
        """
        import cv2
        from .viz import candidates_row, matches_panel, vstack
        q = load_gray(rgb, self.resize)
        imgs, texts = [], []
        for c in loc.candidates[:n_show]:
            img = cv2.imread(str(self.db_path(c["db_index"])), cv2.IMREAD_GRAYSCALE)
            imgs.append(img if img is not None else np.full_like(q, 60))
            texts.append(f"#{c['rank']} ({c['rank_before']})  {c['inliers']} inl")
        ok = list(ok[:len(imgs)]) if ok is not None else [None] * len(imgs)
        rows = [candidates_row(q, imgs, texts, ok, h=h, title=f"{self.method} + {self.verifier}")]
        if loc.best_matches_xy is not None and self.db_path(loc.best["db_index"]).exists():
            db = load_gray(str(self.db_path(loc.best["db_index"])), self.resize)
            rows.append(matches_panel(q, db, *loc.best_matches_xy, h=h + 80))
        return vstack(rows)


# --------------------------------------------------------------------------
# Evaluación offline del localizador (mismas consultas que la ruta)
# --------------------------------------------------------------------------
def evaluate(map_file: str, route: str, method: str, verifier: str, top_n: int = 10, device: str = "cuda",
             log=print, min_inliers: int = 0) -> dict:
    """Pasa las consultas de la ruta por Localizer, como lo haría el nodo, y mide Recall@1 y tiempos."""
    from PIL import Image
    ds = load_route(route, Path(route).name)
    loc = Localizer(map_file, method, verifier, top_n, device, rerank_min_inliers=min_inliers)
    if [Path(p).name for p in ds.db_paths] != loc.db_names:
        raise ValueError("La base de la ruta no coincide con la del mapa")
    idx, times = [], []
    for qi, p in enumerate(ds.q_paths):
        r = loc.localize(np.asarray(Image.open(p).convert("RGB")), query_id=qi)
        idx.append([c["db_index"] for c in r.candidates])
        times.append(r.ms["total"])
    rec = recall_at(np.array(idx), ds.positives, [1, 5, 10])
    out = {"metodo": method, "verificacion": verifier, "min_inliers": min_inliers,
           **{f"R@{n}": round(v, 2) for n, v in rec.items()},
           "ms_mediana": round(float(np.median(times)), 1), "n_consultas": ds.n_q}
    log(json.dumps(out))
    return out


def load_map_config(path: str | None, overrides: list[str]) -> MapConfig:
    raw = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    for ov in overrides:
        key, _, value = ov.partition("=")
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    return _from_dict(MapConfig, copy.deepcopy(raw))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mapa y localización con AnyLoc, CLS, VLAD-SIFT o BoVW")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="arma el mapa con la base de una ruta")
    b.add_argument("--route", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--config", help="YAML con los campos de MapConfig")
    b.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR")
    e = sub.add_parser("eval", help="ubica las consultas de la ruta con el mapa")
    e.add_argument("--map", required=True)
    e.add_argument("--route", required=True)
    e.add_argument("--method", default="anyloc", choices=METHODS)
    e.add_argument("--verifier", default="xfeat-fundamental", choices=("none",) + VERIFIERS)
    e.add_argument("--top-n", type=int, default=10)
    e.add_argument("--device", default="cuda")
    e.add_argument("--min-inliers", type=int, default=0, help="umbral del re-ranking (ver rerank.reorder)")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        cfg = load_map_config(args.config, args.set + [f"route={args.route}"])
        build_map(cfg, args.out)
    else:
        evaluate(args.map, args.route, args.method, args.verifier, args.top_n, args.device,
                 min_inliers=args.min_inliers)


if __name__ == "__main__":
    sys.exit(main())
