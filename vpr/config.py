"""Configuración de un experimento (decisión D10: YAML leído en dataclasses).

Un archivo YAML describe un experimento. Los valores que no aparecen toman
los de las dataclasses de abajo. Las listas `layers`, `facets` y
`num_clusters` se resuelven en una sola pasada por las imágenes. Lo que
obliga a repetir la pasada (otro modelo, otra resolución) va en `sweep`,
que genera una corrida por cada combinación.

Ejemplo de uso:
    cfgs = load_configs("configs/e1_reproduccion.yaml", ["device=cpu"])
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class VocabConfig:
    mode: str = "domain"                 # domain: un vocabulario con las bases de `datasets`; map: uno por dataset
    datasets: list[str] = field(default_factory=lambda: ["baidu", "gardens", "17places"])
    resize: str = "320x320"              # el original arma el vocabulario a 320x320
    max_patches_per_image: int | None = None   # submuestra por imagen (None = todos los parches)
    facets_per_pass: int | None = None   # cuántas (capa, faceta) juntar en RAM por pasada (None = todas)
    fallback: str = "map"                # si falta un dataset del dominio: "map" o "error"


@dataclass
class KMeansConfig:
    n_init: int = 3
    max_iter: int = 100
    tol: float = 1e-4
    seed: int = 0


@dataclass
class VladConfig:
    intra_norm: bool = True
    power_norm: float | None = None


@dataclass
class ExperimentConfig:
    name: str = "experimento"
    data_root: str = "data"
    datasets: list[str] = field(default_factory=lambda: ["gardens", "baidu"])
    model: str = "dinov2_vitg14"
    dinov2_repo: str | None = "third_party/dinov2"   # clon local de DINOv2 (lo crea scripts/setup_env.sh)
    pretrained: bool = True
    layers: list[int] = field(default_factory=lambda: [31])
    facets: list[str] = field(default_factory=lambda: ["value"])
    num_clusters: list[int] = field(default_factory=lambda: [32])
    aggregations: list[str] = field(default_factory=lambda: ["vlad"])   # vlad, gem, cls
    eval_resize: dict[str, str] = field(default_factory=lambda: {"gardens": "native", "baidu": "480x640"})
    vocab: VocabConfig = field(default_factory=VocabConfig)
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)
    vlad: VladConfig = field(default_factory=VladConfig)
    recall_at: list[int] = field(default_factory=lambda: [1, 5, 10])
    batch_size: int = 4
    num_workers: int = 4
    device: str = "cuda"
    fp16: bool = True
    cache_dir: str = "cache"
    results_csv: str = "results/resultados.csv"
    save_topk: int = 10                  # candidatos por consulta que se guardan para el re-ranking (0 = no guardar)
    rankings_dir: str = "results/rankings"

    def to_dict(self) -> dict:
        return asdict(self)


def _from_dict(cls, data: dict):
    """Construye una dataclass desde un diccionario, avisando de claves desconocidas."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise KeyError(f"Claves desconocidas en {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        default = getattr(cls(), k) if k in known else None
        kwargs[k] = _from_dict(type(default), v) if is_dataclass(default) and isinstance(v, dict) else v
    return cls(**kwargs)


def _set_dotted(d: dict, key: str, value):
    """d['a']['b'] = value para la clave 'a.b'."""
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def _fmt(v) -> str:
    """Texto corto de un valor de barrido, para el nombre de la corrida."""
    if isinstance(v, dict):
        return "/".join(f"{k}:{_fmt(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "+".join(_fmt(x) for x in v)
    return str(v)


def load_configs(path: str | Path, overrides: list[str] | None = None) -> list[ExperimentConfig]:
    """Lee un YAML y devuelve una configuración por cada variante de `sweep`.

    `sweep` puede escribirse de dos formas:
    - un diccionario {clave: [valores]}: se corre el producto de todas las
      listas (todas las combinaciones),
    - una lista de diccionarios [{clave: valor, ...}, ...]: se corre cada
      elemento tal cual, útil cuando dos valores van juntos (p. ej. cada
      tamaño de modelo con su propia capa).

    overrides son textos "clave.punteada=valor" (el valor se interpreta como
    YAML), útiles para cambiar algo desde la línea de comandos sin editar el
    archivo, p. ej. "device=cpu" o "eval_resize.baidu=320x320".
    """
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for ov in overrides or []:
        key, _, value = ov.partition("=")
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    sweep = raw.pop("sweep", None) or {}
    if isinstance(sweep, list):
        variants = [dict(v) for v in sweep]
    else:
        keys = list(sweep)
        variants = [dict(zip(keys, combo)) for combo in itertools.product(*(sweep[k] for k in keys))]
    out = []
    for var in variants or [{}]:
        d = copy.deepcopy(raw)
        for k, v in var.items():
            _set_dotted(d, k, v)
        cfg = _from_dict(ExperimentConfig, d)
        if var:
            cfg.name = cfg.name + "[" + ",".join(f"{k.split('.')[-1]}={_fmt(v)}" for k, v in var.items()) + "]"
        out.append(cfg)
    return out
