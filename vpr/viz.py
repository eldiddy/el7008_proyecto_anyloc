"""Figuras del re-ranking: candidatos antes y después, y líneas de inliers.

Las mismas funciones arman la imagen de depuración que publica el nodo de
ROS 2, así que lo que aparece en el informe es lo que se ve en la demo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

GREEN, RED, WHITE, GRAY = (60, 170, 60), (40, 40, 210), (255, 255, 255), (90, 90, 90)


def thumb(img: np.ndarray, h: int) -> np.ndarray:
    """Imagen en color de alto h, manteniendo la proporción."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def label(img: np.ndarray, text: str, color=WHITE) -> np.ndarray:
    """Escribe un texto corto arriba a la izquierda, sobre una franja oscura."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def framed(img: np.ndarray, color, width: int = 4) -> np.ndarray:
    return cv2.copyMakeBorder(img, width, width, width, width, cv2.BORDER_CONSTANT, value=color)


def hstack(imgs: Sequence[np.ndarray], gap: int = 6) -> np.ndarray:
    h = max(i.shape[0] for i in imgs)
    cols = []
    for i in imgs:
        cols.append(cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, gap, cv2.BORDER_CONSTANT, value=WHITE))
    return np.hstack(cols)


def vstack(imgs: Sequence[np.ndarray], gap: int = 6) -> np.ndarray:
    w = max(i.shape[1] for i in imgs)
    rows = []
    for i in imgs:
        rows.append(cv2.copyMakeBorder(i, 0, gap, 0, w - i.shape[1], cv2.BORDER_CONSTANT, value=WHITE))
    return np.vstack(rows)


def candidates_row(q_img: np.ndarray, cand_imgs: Sequence[np.ndarray], texts: Sequence[str],
                   ok: Sequence[bool | None], h: int = 160, title: str = "consulta") -> np.ndarray:
    """Consulta y candidatos en fila. ok=True marco verde, False rojo, None gris (sin ground truth)."""
    tiles = [framed(label(thumb(q_img, h), title), GRAY)]
    for img, t, good in zip(cand_imgs, texts, ok):
        color = GRAY if good is None else (GREEN if good else RED)
        tiles.append(framed(label(thumb(img, h), t), color))
    return hstack(tiles)


def matches_panel(q_img: np.ndarray, db_img: np.ndarray, xy_q: np.ndarray, xy_db: np.ndarray,
                  h: int = 240, max_lines: int = 150) -> np.ndarray:
    """Consulta y candidato lado a lado con una línea por calce inlier."""
    a, b = thumb(q_img, h), thumb(db_img, h)
    sa, sb = h / q_img.shape[0], h / db_img.shape[0]
    out = np.hstack([a, b])
    step = max(1, len(xy_q) // max_lines)
    for (x1, y1), (x2, y2) in zip(xy_q[::step], xy_db[::step]):
        p1 = (int(x1 * sa), int(y1 * sa))
        p2 = (int(x2 * sb) + a.shape[1], int(y2 * sb))
        cv2.line(out, p1, p2, GREEN, 1, cv2.LINE_AA)
        cv2.circle(out, p1, 2, GREEN, -1)
        cv2.circle(out, p2, 2, GREEN, -1)
    return label(out, f"{len(xy_q)} inliers")


def save_rerank_figure(cfg, ds, tag, verifier, idx, new_idx, inliers, q_feats, db_feats, n_show: int = 5,
                       sub: str | None = None):
    """Guarda figuras de ejemplo: consultas donde el re-ranking corrigió el primer candidato
    y donde lo empeoró, en partes iguales; si faltan, se completa con las primeras consultas."""
    from .local import load_gray
    from .data import Resize
    from .rerank import verify
    pos = [set(p.tolist()) for p in ds.positives]
    fixed = [i for i in range(len(idx)) if idx[i, 0] not in pos[i] and new_idx[i, 0] in pos[i]]
    broke = [i for i in range(len(idx)) if idx[i, 0] in pos[i] and new_idx[i, 0] not in pos[i]]
    n_broke = min(len(broke), cfg.n_figures // 2)
    chosen = fixed[: cfg.n_figures - n_broke] + broke[:n_broke]
    chosen += [i for i in range(len(idx)) if i not in chosen][: cfg.n_figures - len(chosen)]
    resize = Resize(cfg.eval_resize.get(ds.name, "native"))
    out_dir = Path(cfg.figures_dir) / ds.name / tag / (sub or verifier)
    out_dir.mkdir(parents=True, exist_ok=True)
    for qi in chosen:
        q_img = load_gray(ds.q_paths[qi], resize)
        inl_of = dict(zip(idx[qi].tolist(), inliers[qi].tolist()))
        rows = []
        for name, order in (("antes", idx[qi]), ("despues", new_idx[qi])):
            imgs = [load_gray(ds.db_paths[d], resize) for d in order[:n_show]]
            texts = [f"#{k + 1}  {inl_of[int(d)]} inl" for k, d in enumerate(order[:n_show])]
            rows.append(candidates_row(q_img, imgs, texts, [int(d) in pos[qi] for d in order[:n_show]],
                                       title=f"consulta {qi} ({name})"))
        best = int(new_idx[qi, 0])
        _, m = verify(q_feats[qi], db_feats[best], verifier, cfg.params,
                      np.random.default_rng((cfg.params.seed, qi, best)))
        rows.append(matches_panel(q_img, load_gray(ds.db_paths[best], resize),
                                  q_feats[qi].xy[m[:, 0]], db_feats[best].xy[m[:, 1]]))
        kind = "corrige" if qi in fixed else ("empeora" if qi in broke else "ejemplo")
        cv2.imwrite(str(out_dir / f"{kind}_consulta{qi:04d}.jpg"), vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
