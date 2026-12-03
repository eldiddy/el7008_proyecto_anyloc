"""Tests del localizador (vpr/localizer.py): mapa, consulta en memoria y re-ranking.

Usan la ruta sintética de test_parte2 (6 lugares, consultas rotadas 8°).
Los que usan DINOv2 corren con ViT-S/14 de pesos aleatorios desde el clon
local, así que no descargan nada.
"""
import json

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from conftest import dinov2_repo, needs_dinov2
from test_parte2 import XFEAT_REPO, make_route, needs_xfeat
from vpr.localizer import Localizer, MapConfig, build_map, evaluate


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


@pytest.fixture
def sift_map(tmp_path):
    route = tmp_path / "ruta"
    make_route(route)
    cfg = MapConfig(route=str(route), methods=["vlad-sift", "bovw"], local=["sift"], sift_vlad_clusters=4,
                    bovw_words=64, max_kp=400, vocab_max_desc=5000, device="cpu",
                    cache_dir=str(tmp_path / "cache"))
    cfg.kmeans.n_init = 1
    build_map(cfg, tmp_path / "mapa.pt", log=lambda *_: None)
    return tmp_path / "mapa.pt", route


@pytest.mark.parametrize("method", ["vlad-sift", "bovw"])
@pytest.mark.parametrize("verifier", ["none", "sift-semejanza", "sift-fundamental"])
def test_localiza_cada_consulta_en_su_lugar(sift_map, method, verifier):
    mapa, route = sift_map
    loc = Localizer(mapa, method, verifier, top_n=5, device="cpu")
    for i in range(6):
        r = loc.localize(rgb(route / "query" / f"{i:06d}.png"), query_id=i)
        assert r.best["db_index"] == i, (method, verifier, i)
        assert r.best["x"] == pytest.approx(10.0 * i)
        assert [c["rank"] for c in r.candidates] == [1, 2, 3, 4, 5]
        if verifier != "none":
            assert r.best["inliers"] > max(c["inliers"] for c in r.candidates[1:])


def test_resultado_en_json_e_imagen_de_depuracion(sift_map):
    mapa, route = sift_map
    loc = Localizer(mapa, "vlad-sift", "sift-fundamental", top_n=4, device="cpu")
    img = rgb(route / "query" / "000002.png")
    r = loc.localize(img)
    d = json.loads(r.to_json())
    assert d["best"]["db_index"] == 2 and set(d["ms"]) >= {"global", "search", "verify", "total"}
    dbg = loc.debug_image(img, r, n_show=4)
    assert dbg.dtype == np.uint8 and dbg.ndim == 3 and dbg.shape[2] == 3


def test_umbral_inalcanzable_deja_el_orden_del_descriptor_global(sift_map):
    mapa, route = sift_map
    sin = Localizer(mapa, "bovw", "none", top_n=5, device="cpu")
    con = Localizer(mapa, "bovw", "sift-fundamental", top_n=5, device="cpu", rerank_min_inliers=10 ** 6)
    img = rgb(route / "query" / "000003.png")
    a, b = sin.localize(img), con.localize(img)
    assert [c["db_index"] for c in a.candidates] == [c["db_index"] for c in b.candidates]
    assert all(c["rank"] == c["rank_before"] for c in b.candidates)


def test_evaluate_da_recall_completo(sift_map):
    mapa, route = sift_map
    out = evaluate(str(mapa), str(route), "bovw", "sift-semejanza", top_n=5, device="cpu", log=lambda *_: None)
    assert out["R@1"] == 100.0 and out["n_consultas"] == 6


def test_errores_claros(sift_map):
    mapa, _ = sift_map
    with pytest.raises(ValueError, match="no trae el método"):
        Localizer(mapa, "anyloc", "none", device="cpu")
    with pytest.raises(ValueError, match="puntos xfeat"):
        Localizer(mapa, "bovw", "xfeat-fundamental", device="cpu")
    with pytest.raises(ValueError, match="Métodos desconocidos"):
        build_map(MapConfig(route="x", methods=["netvlad"]), "x.pt")


@needs_dinov2
def test_anyloc_y_cls_imagen_en_memoria_igual_que_archivo(tmp_path):
    """Una imagen de la base pasada en memoria da el mismo descriptor que guardó el mapa.

    Con pesos aleatorios hay que fijar la semilla antes de cargar el modelo,
    para que el mapa y el localizador tengan la misma red.
    """
    route = tmp_path / "ruta"
    make_route(route, n=4)
    cfg = MapConfig(route=str(route), methods=["anyloc", "cls"], local=["sift"], model="dinov2_vits14",
                    dinov2_repo=dinov2_repo(), pretrained=False, layer=5, num_clusters=4, resize="native",
                    vocab_resize="112x112", max_kp=300, device="cpu", cache_dir=str(tmp_path / "cache"))
    cfg.kmeans.n_init = 1
    torch.manual_seed(0)
    build_map(cfg, tmp_path / "mapa.pt", log=lambda *_: None)
    for method in ("anyloc", "cls"):
        torch.manual_seed(0)
        loc = Localizer(tmp_path / "mapa.pt", method, "none", top_n=4, device="cpu")
        for i in range(4):
            r = loc.localize(rgb(route / "db" / f"{i:06d}.png"))
            assert r.best["db_index"] == i
            assert r.best["similarity"] == pytest.approx(1.0, abs=1e-4), method


@needs_xfeat
def test_xfeat_en_el_localizador(tmp_path):
    route = tmp_path / "ruta"
    make_route(route, n=4)
    cfg = MapConfig(route=str(route), methods=["vlad-sift"], local=["xfeat"], sift_vlad_clusters=4,
                    max_kp=400, vocab_max_desc=5000, device="cpu", cache_dir=str(tmp_path / "cache"))
    cfg.kmeans.n_init = 1
    build_map(cfg, tmp_path / "mapa.pt", log=lambda *_: None)
    loc = Localizer(tmp_path / "mapa.pt", "vlad-sift", "xfeat-fundamental", top_n=4, device="cpu")
    for i in range(4):
        assert loc.localize(rgb(route / "query" / f"{i:06d}.png")).best["db_index"] == i
