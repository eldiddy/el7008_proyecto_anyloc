"""Junta los dos recorridos grabados con grabar_zed.py en una ruta con el formato de data.load_route.

Cada recorrido trae sus posiciones en el marco de la odometría de la ZED, con
el origen donde partió el robot. Si el robot partió del mismo punto pero un
poco girado, el segundo recorrido queda rotado respecto del primero y el error
crece con la distancia al inicio (5° son unos 9 m a 100 m), lo que dejaría
consultas sin ninguna imagen correcta dentro del radio de 5 m.

Por eso las posiciones del segundo recorrido se llevan al marco del primero con
una transformación rígida en el plano (rotación y traslación, sin escala),
ajustada con ICP entre las dos trayectorias. ICP alterna dos pasos: a cada
posición del segundo recorrido le asigna la más cercana del primero y, con esos
pares, calcula la mejor rotación y traslación por mínimos cuadrados (Kabsch).
Solo usa las posiciones, nunca las imágenes, así que no le da información al
reconocimiento de lugares. Es la misma idea de alinear trayectorias antes de
medir el error en odometría.

Las posiciones originales quedan en query_poses_zed.csv y el ajuste en
alineacion.json. Las imágenes no se copian: db/ y query/ son enlaces a las
carpetas de cada recorrido.

    python scripts/armar_ruta.py --db ~/rutas/ruta_campus --query ~/rutas/ruta_campus_query --out data/campus

Solo necesita numpy (matplotlib es opcional, para la figura de las trayectorias).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

RADIUS = 5.0            # metros, el mismo radio de data.load_route


def read_poses(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r["filename"] for r in rows], np.array([[float(r["x"]), float(r["y"])] for r in rows])


def write_poses(path: Path, names: list[str], xy: np.ndarray):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "x", "y"])
        for n, (x, y) in zip(names, xy):
            w.writerow([n, f"{x:.3f}", f"{y:.3f}"])


def nearest(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Para cada punto de src, el índice y la distancia del más cercano de dst."""
    d = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
    j = d.argmin(1)
    return j, d[np.arange(len(src)), j]


def kabsch_2d(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotación R y traslación t que minimizan sum ||R src_i + t - dst_i||²."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - mu_s).T @ (dst - mu_d))
    d = np.sign(np.linalg.det(vt.T @ u.T))          # evita una reflexión
    r = vt.T @ np.diag([1.0, d]) @ u.T
    return r, mu_d - r @ mu_s


def align_icp(src: np.ndarray, dst: np.ndarray, iters: int = 100, tol: float = 1e-6):
    """ICP punto a punto. Parte de la identidad porque ambos recorridos parten del mismo lugar."""
    r, t = np.eye(2), np.zeros(2)
    prev = np.inf
    for _ in range(iters):
        j, dist = nearest(src @ r.T + t, dst)
        r, t = kabsch_2d(src, dst[j])
        err = float(np.mean(dist ** 2))
        if abs(prev - err) < tol:
            break
        prev = err
    return r, t


def coverage(q: np.ndarray, db: np.ndarray, radius: float = RADIUS) -> dict:
    _, d = nearest(q, db)
    return {"mediana_m": round(float(np.median(d)), 2), "p90_m": round(float(np.percentile(d, 90)), 2),
            "max_m": round(float(d.max()), 2), "consultas_con_positivo": int((d <= radius).sum()),
            "consultas": len(q)}


def link(target: Path, name: Path):
    name.symlink_to(target.resolve(), target_is_directory=True)


def save_figure(path: Path, db: np.ndarray, q_zed: np.ndarray, q: np.ndarray):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True, sharey=True)
    for ax, other, title in ((axes[0], q_zed, "consultas sin alinear"), (axes[1], q, "consultas alineadas")):
        ax.plot(db[:, 0], db[:, 1], ".-", ms=3, label="base (recorrido 1)")
        ax.plot(other[:, 0], other[:, 1], ".-", ms=3, label="consultas (recorrido 2)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build(db_dir: Path, query_dir: Path, out: Path) -> dict:
    db_dir, query_dir, out = Path(db_dir), Path(query_dir), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} ya tiene archivos")
    db_names, db = read_poses(db_dir / "db_poses.csv")
    q_names, q_zed = read_poses(query_dir / "query_poses.csv")
    for folder, names in ((db_dir / "db", db_names), (query_dir / "query", q_names)):
        missing = [n for n in names if not (folder / n).exists()]
        if missing:
            raise FileNotFoundError(f"faltan {len(missing)} imágenes en {folder}, por ejemplo {missing[0]}")

    r, t = align_icp(q_zed, db)
    q = q_zed @ r.T + t
    info = {
        "rotacion_grados": round(math.degrees(math.atan2(r[1, 0], r[0, 0])), 3),
        "traslacion_m": [round(float(v), 3) for v in t],
        "antes": coverage(q_zed, db),
        "despues": coverage(q, db),
        "radio_m": RADIUS,
        "base": str(db_dir.resolve()),
        "consultas": str(query_dir.resolve()),
    }
    out.mkdir(parents=True, exist_ok=True)
    link(db_dir / "db", out / "db")
    link(query_dir / "query", out / "query")
    write_poses(out / "db_poses.csv", db_names, db)
    write_poses(out / "query_poses.csv", q_names, q)
    write_poses(out / "query_poses_zed.csv", q_names, q_zed)
    (out / "alineacion.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    save_figure(out / "trayectorias.png", db, q_zed, q)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Arma una ruta (db + query) alineando el segundo recorrido al primero")
    ap.add_argument("--db", required=True, type=Path, help="carpeta del recorrido 1 (db/ y db_poses.csv)")
    ap.add_argument("--query", required=True, type=Path, help="carpeta del recorrido 2 (query/ y query_poses.csv)")
    ap.add_argument("--out", required=True, type=Path, help="carpeta nueva de la ruta, por ejemplo data/campus")
    a = ap.parse_args(argv)
    info = build(a.db.expanduser(), a.query.expanduser(), a.out.expanduser())
    b, d = info["antes"], info["despues"]
    print(f"rotación {info['rotacion_grados']:.2f}°, traslación ({info['traslacion_m'][0]:.2f}, "
          f"{info['traslacion_m'][1]:.2f}) m")
    print(f"distancia al vecino de la base, mediana/p90/máx: antes {b['mediana_m']}/{b['p90_m']}/{b['max_m']} m, "
          f"después {d['mediana_m']}/{d['p90_m']}/{d['max_m']} m")
    print(f"consultas con alguna imagen correcta a {RADIUS:.0f} m: antes {b['consultas_con_positivo']}, "
          f"después {d['consultas_con_positivo']} de {d['consultas']}")
    print(f"ruta lista en {a.out}")


if __name__ == "__main__":
    main()
