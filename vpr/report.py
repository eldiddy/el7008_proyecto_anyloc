"""Tablas de resultados a partir del CSV que escribe vpr.run.

Imprime una tabla Markdown por experimento y, para la reproducción, la
compara con los valores publicados. Usa solo la biblioteca estándar para
poder correrlo en cualquier máquina con el CSV traído del PC del AMTC.

Uso:
    python -m vpr.report results/resultados.csv > results/tablas.md
    python -m vpr.report results/resultados.csv --rerank results/rerank.csv > results/tablas.md
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

# Keetha et al., "AnyLoc: Towards Universal Visual Place Recognition",
# RA-L 2024, Tabla III (R@1 / R@5). Solo las filas usadas en la comparación.
PAPER = {
    ("vlad", "baidu"): (75.2, 87.6),
    ("vlad", "gardens"): (95.5, 99.5),
    ("cls", "baidu"): (49.2, 64.6),
    ("cls", "gardens"): (71.5, 96.0),
}

COLS = ["dataset", "modelo", "agregacion", "capa", "faceta", "K", "vocabulario",
        "resize_eval", "power_norm", "R@1", "R@5", "R@10", "ms_por_imagen", "mem_gpu_gb"]


def base_name(name: str) -> str:
    """'e2_capas[layers=31]' -> 'e2_capas'."""
    return name.split("[")[0]


def table(rows: list[dict], cols: list[str]) -> str:
    cols = [c for c in cols if any(r.get(c, "") != "" for r in rows)]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def comparison(rows: list[dict]) -> str:
    out = ["| dataset | agregación | capa | faceta | K | R@1 nuestro | R@1 paper | R@5 nuestro | R@5 paper "
           "| vocabulario |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ref = PAPER.get((r["agregacion"], r["dataset"]))
        if ref is None or r["modelo"] != "dinov2_vitg14":
            continue
        out.append(f"| {r['dataset']} | {r['agregacion']} | {r.get('capa', '')} | {r.get('faceta', '')} "
                   f"| {r.get('K', '')} | {r['R@1']} | {ref[0]} | {r['R@5']} | {ref[1]} "
                   f"| {r.get('vocabulario', '')} |")
    return "\n".join(out)


RERANK_COLS = ["dataset", "ranking", "verificacion", "min_inliers", "R@1_antes", "R@1", "R@5_antes", "R@5",
               "inliers_mediana_top1_antes", "inliers_mediana_top1", "ms_por_consulta_1_nucleo"]


def rerank_tables(path: str) -> str:
    """Tabla de E11: R@1 y R@5 antes y después de reordenar, una fila por ranking, verificación y umbral."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    latest = {}
    for r in rows:
        latest[tuple(r.get(c, "") for c in ("experimento", "dataset", "ranking", "verificacion",
                                             "min_inliers"))] = r
    out = []
    for exp in sorted({base_name(r["experimento"]) for r in latest.values()}):
        g = sorted((r for r in latest.values() if base_name(r["experimento"]) == exp),
                   key=lambda r: (r["dataset"], r["verificacion"], int(r.get("min_inliers") or 0)))
        out.append(f"## {exp}\n\n" + table(g, RERANK_COLS) + "\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--rerank", help="CSV de vpr.rerank (E11)")
    args = ap.parse_args(argv)
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    # Si un experimento se corrió más de una vez, vale la última fila de cada configuración.
    latest = {}
    for r in rows:
        key = tuple(r.get(c, "") for c in ("experimento", "dataset", "agregacion", "capa", "faceta", "K"))
        latest[key] = r
    groups = defaultdict(list)
    for r in latest.values():
        groups[base_name(r["experimento"])].append(r)
    for exp in sorted(groups):
        g = sorted(groups[exp], key=lambda r: (r["dataset"], r["agregacion"], r["experimento"]))
        print(f"## {exp}\n")
        if exp == "e1" or exp.startswith(("e1_", "e12_")):          # los que usan ViT-g como el paper
            print("Comparación con la Tabla III del paper (R@1 y R@5, %):\n")
            print(comparison(g) + "\n")
        print(table(g, ["experimento"] + COLS) + "\n")
    if args.rerank:
        print(rerank_tables(args.rerank))


if __name__ == "__main__":
    main()
