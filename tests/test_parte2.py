"""Tests de la parte 2: características locales, BoVW, VLAD-SIFT, rutas propias y re-ranking.

Usan imágenes sintéticas con textura (rectángulos y círculos al azar), que
SIFT detecta bien, y transformaciones conocidas para saber qué debería salir.
No descargan nada; los que necesitan XFeat se saltan si falta su clon local.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from vpr.bovw import bovw, fit_vocabulary, idf_weights, vlad_sift, word_counts
from vpr.data import Resize, load_dataset
from vpr.local import LocalFeatures, XFeat, load_gray, root_sift, sift
from vpr.rerank import (RerankParams, match_ratio, ransac_fundamental, ransac_similarity, reorder,
                        verify, verify_pairs)
from vpr.retrieval import load_ranking, save_ranking

XFEAT_REPO = Path(os.environ.get("XFEAT_REPO") or
                  Path(__file__).resolve().parents[1] / "third_party" / "accelerated_features")
needs_xfeat = pytest.mark.skipif(not (XFEAT_REPO / "hubconf.py").exists(), reason="falta el clon local de XFeat")


def textured(seed: int, size=(320, 240)) -> np.ndarray:
    """Imagen en grises con figuras al azar: muchas esquinas y bordes para SIFT."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w), 128, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        c = int(rng.integers(256))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(3, 20)), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def rotate(img: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
    h, w = img.shape
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale), (w, h),
                          borderValue=128)


# --------------------------------------------------------------------------
# Características locales
# --------------------------------------------------------------------------
def test_sift_y_rootsift():
    f = sift(textured(0), max_kp=300)
    assert 50 < len(f) <= 300
    assert f.desc.dtype == np.uint8 and f.desc.shape[1] == 128
    r = root_sift(f.desc)
    assert np.allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-4)   # norma L2 = 1, lo que espera el k-means


def test_sift_imagen_plana_no_falla():
    f = sift(np.full((100, 100), 128, np.uint8))
    assert len(f) == 0 and f.desc.shape == (0, 128)


def test_load_gray_respeta_el_tamano(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), textured(1, (640, 480)))
    assert load_gray(str(p), Resize("240x320")).shape == (240, 320)
    assert load_gray(str(p), Resize("native")).shape == (480, 640)


# --------------------------------------------------------------------------
# BoVW y VLAD-SIFT
# --------------------------------------------------------------------------
def test_idf_baja_para_palabras_comunes():
    counts = torch.tensor([[3., 0., 1.], [2., 1., 0.], [5., 1., 0.]])
    idf = idf_weights(counts)
    assert idf[0] == 0 and 0 < idf[1] < idf[2]     # la palabra 0 está en todas las imágenes: no distingue
    v = bovw(counts, idf)
    assert torch.allclose(v.norm(dim=1), torch.ones(3))


def test_bovw_y_vlad_sift_reconocen_la_misma_imagen():
    """Base de 6 imágenes distintas; la consulta es la imagen 3 rotada: debe quedar primera.

    Con 16 palabras y 6 imágenes todas las palabras salen en todas las imágenes,
    el idf queda en cero y BoVW no distingue nada. Por eso BoVW usa 64 palabras.
    """
    db = [sift(textured(s), 400) for s in range(6)]
    q = [sift(rotate(textured(3), 15, 0.9), 400)]
    centers = fit_vocabulary(db, 64, max_desc=5000, n_init=1)
    assert centers.shape == (64, 128)
    counts_db = word_counts(db, centers)
    idf = idf_weights(counts_db)
    s_bovw = bovw(word_counts(q, centers), idf) @ bovw(counts_db, idf).T
    assert int(s_bovw.argmax()) == 3
    centers = fit_vocabulary(db, 16, max_desc=5000, n_init=1)
    s_vlad = vlad_sift(q, centers) @ vlad_sift(db, centers).T
    assert vlad_sift(db, centers).shape == (6, 16 * 128)
    assert int(s_vlad.argmax()) == 3


def test_vlad_sift_imagen_sin_puntos_queda_en_cero():
    vacia = LocalFeatures(np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32),
                          np.zeros((0, 128), np.uint8), (10, 10))
    centers = torch.nn.functional.normalize(torch.randn(4, 128), dim=1)
    assert vlad_sift([vacia], centers).abs().sum() == 0


# --------------------------------------------------------------------------
# Ruta propia y rankings guardados
# --------------------------------------------------------------------------
def make_route(root: Path, n=6):
    """Ruta sintética: base y consultas con la misma textura por lugar, cada 10 m."""
    for split, rot in (("db", 0), ("query", 8)):
        (root / split).mkdir(parents=True, exist_ok=True)
        lines = ["filename,x,y"]
        for i in range(n):
            cv2.imwrite(str(root / split / f"{i:06d}.png"), rotate(textured(50 + i), rot))
            lines.append(f"{i:06d}.png,{10.0 * i:.1f},{0.5 if split == 'query' else 0.0}")
        (root / f"{split}_poses.csv").write_text("\n".join(lines))


def test_ruta_propia_y_positivos_por_radio(tmp_path):
    make_route(tmp_path / "data" / "ruta")
    ds = load_dataset("ruta", tmp_path / "data")
    assert (ds.n_db, ds.n_q) == (6, 6)
    assert all(list(p) == [i] for i, p in enumerate(ds.positives))   # a 0.5 m de su lugar y a >9 m del resto


def test_guardar_y_leer_ranking(tmp_path):
    idx = np.array([[2, 0, 1]])
    f = save_ranking(tmp_path, "ruta", "sift_vlad_K4", idx, np.array([[0.9, 0.5, 0.1]]), ["a", "b", "c"], ["q"])
    r = load_ranking(f)
    assert r["idx"].tolist() == [[2, 0, 1]] and list(r["db_paths"]) == ["a", "b", "c"]


# --------------------------------------------------------------------------
# Re-ranking
# --------------------------------------------------------------------------
def test_ransac_semejanza_de_la_tarea2_con_rotacion():
    """Con una rotación y escala conocidas casi todos los calces son inliers.

    Si el signo del ángulo estuviera al revés respecto de OpenCV, solo
    quedarían inliers cerca del centro de rotación (comprobado al escribirlo).
    """
    base = textured(7)
    fq, fdb = sift(rotate(base, 25, 0.8), 500), sift(base, 500)
    m = match_ratio(root_sift(fq.desc), root_sift(fdb.desc), 0.75)
    inl = ransac_similarity(fq, fdb, m, tries=100, thresh=5.0, rng=np.random.default_rng(0))
    assert len(m) > 30 and inl.mean() > 0.8


def test_verificacion_separa_lugar_correcto_de_incorrecto():
    p = RerankParams()
    rng = np.random.default_rng(0)
    q = sift(rotate(textured(11), 10, 0.95), 500)
    bueno, malo = sift(textured(11), 500), sift(textured(12), 500)
    for v in ("sift-semejanza", "sift-fundamental"):
        n_bueno, m = verify(q, bueno, v, p, rng)
        n_malo, _ = verify(q, malo, v, p, rng)
        assert n_bueno > 3 * max(n_malo, 5), v
        assert m.shape == (n_bueno, 2)


@needs_xfeat
def test_xfeat_fundamental_separa_lugar_correcto_de_incorrecto():
    xf = XFeat(500)
    q = xf(rotate(textured(11), 10, 0.95))
    bueno, malo = xf(textured(11)), xf(textured(12))
    assert q.desc.shape[1] == 64 and len(q) > 50
    rng = np.random.default_rng(0)
    n_bueno, _ = verify(q, bueno, "xfeat-fundamental", RerankParams(), rng)
    n_malo, _ = verify(q, malo, "xfeat-fundamental", RerankParams(), rng)
    assert n_bueno > 3 * max(n_malo, 5)


def test_fundamental_con_pocos_calces_da_cero():
    f = sift(textured(3), 50)
    assert ransac_fundamental(f, f, np.array([[0, 0], [1, 1]]), 3.0, 100).sum() == 0


def test_reorder_por_inliers_y_desempate_por_similitud():
    idx = np.array([[10, 20, 30, 40]])
    sim = np.array([[0.9, 0.8, 0.7, 0.6]])
    inl = np.array([[5, 50, 5, 0]])
    assert reorder(idx, sim, inl).tolist() == [[20, 10, 30, 40]]


def test_reorder_con_umbral_deja_el_orden_global_si_nadie_lo_alcanza():
    idx = np.array([[10, 20, 30, 40], [10, 20, 30, 40]])
    sim = np.array([[0.9, 0.8, 0.7, 0.6]] * 2)
    inl = np.array([[3, 9, 1, 0], [3, 9, 40, 0]])
    assert reorder(idx, sim, inl, min_inliers=15).tolist() == [[10, 20, 30, 40], [30, 10, 20, 40]]
    assert reorder(idx, sim, inl, min_inliers=0).tolist() == [[20, 10, 30, 40], [30, 20, 10, 40]]


def test_report_compara_e12_con_el_paper_y_arma_la_tabla_de_e11(tmp_path, capsys):
    from vpr import report
    res = tmp_path / "res.csv"
    res.write_text("experimento,dataset,modelo,agregacion,capa,faceta,K,R@1,R@5\n"
                   "e12_panther,baidu,dinov2_vitg14,vlad,31,value,128,76.66,88.18\n"
                   "e10_baselines,baidu,sift,bovw,,,1024,26.09,48.17\n")
    rr = tmp_path / "rerank.csv"
    rr.write_text("experimento,dataset,ranking,verificacion,min_inliers,R@1_antes,R@1\n"
                  "e11_rerank,gardens,vitg14_cls,xfeat-fundamental,0,72.0,94.5\n"
                  "e11_rerank,gardens,vitg14_cls,xfeat-fundamental,15,72.0,90.0\n")
    report.main([str(res), "--rerank", str(rr)])
    out = capsys.readouterr().out
    assert "| baidu | vlad | 31 | value | 128 | 76.66 | 75.2 |" in out          # e12 contra la Tabla III
    assert out.count("Comparación con la Tabla III") == 1                     # e10 no se compara
    assert "## e11_rerank" in out and "| 15 | 72.0 | 90.0 |" in out


def test_verify_pairs_no_depende_de_los_hilos():
    q = [sift(rotate(textured(s), 12), 300) for s in range(3)]
    db = [sift(textured(s), 300) for s in range(3)]
    pairs = [(i, j) for i in range(3) for j in range(3)]
    a = verify_pairs(pairs, q, db, "sift-semejanza", RerankParams(), workers=1)
    b = verify_pairs(pairs, q, db, "sift-semejanza", RerankParams(), workers=3)
    assert a.tolist() == b.tolist()
    assert all(a[3 * i + i] == a[3 * i:3 * i + 3].max() for i in range(3))   # cada consulta calza más con su lugar


def test_baselines_y_rerank_de_punta_a_punta(tmp_path, monkeypatch):
    """Ruta sintética -> E10 (BoVW y VLAD-SIFT) -> E11 (re-ranking SIFT) sin errores y con recall alto."""
    from vpr import baselines, rerank
    make_route(tmp_path / "data" / "ruta")
    monkeypatch.chdir(tmp_path)
    cfg = baselines.BaselineConfig(datasets=["ruta"], eval_resize={}, max_kp=400, bovw_words=[64],
                                   vlad_clusters=[4], vocab_max_desc=5000)
    cfg.kmeans.n_init = 1
    rows = baselines.run(cfg)
    assert {r["agregacion"] for r in rows} == {"bovw", "vlad"}
    rcfg = rerank.RerankConfig(datasets=["ruta"], eval_resize={}, rankings=["sift_bovw_K64", "sift_vlad_K4"],
                               verifiers=["sift-semejanza", "sift-fundamental"], top_n=5, max_kp=400,
                               workers=2, n_figures=1, min_inliers=[0, 1000])
    out = rerank.run(rcfg)
    assert len(out) == 8 and all(r["R@1"] >= 80 for r in out)
    # con un umbral inalcanzable queda el orden del descriptor global
    assert all(r["R@1"] == r["R@1_antes"] for r in out if r["min_inliers"] == 1000)
    assert any(Path(rcfg.figures_dir).rglob("*.jpg"))
