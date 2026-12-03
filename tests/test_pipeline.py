"""Prueba de punta a punta con datos sintéticos y ViT-S con pesos aleatorios.

No mide calidad (los pesos son aleatorios): verifica que todas las etapas se
conecten, que el CSV tenga una fila por configuración y que la caché evite
recalcular en una segunda corrida.
"""
import csv

import pytest

from conftest import dinov2_repo, needs_dinov2
from vpr.config import load_configs
from vpr.run import run

pytestmark = needs_dinov2


def _write_cfg(tmp_path, data_root, extra=""):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"""
name: humo
data_root: {data_root}
datasets: [gardens, baidu]
model: dinov2_vits14
dinov2_repo: {dinov2_repo()}
pretrained: false
layers: [3, 5]
facets: [value, key]
num_clusters: [2, 4]
aggregations: [vlad, gem, cls]
eval_resize: {{gardens: native, baidu: "112x154"}}
vocab: {{mode: domain, datasets: [baidu, gardens, 17places], resize: "56x56", fallback: map}}
kmeans: {{n_init: 1, max_iter: 10}}
batch_size: 3
num_workers: 0
device: cpu
cache_dir: {tmp_path / 'cache'}
results_csv: {tmp_path / 'res.csv'}
rankings_dir: {tmp_path / 'rankings'}
{extra}
""")
    return cfg


def test_corre_y_usa_cache(tmp_path, synthetic_data, capsys):
    cfg = load_configs(_write_cfg(tmp_path, synthetic_data))[0]
    rows = run(cfg)
    # Por dataset: VLAD 2 capas x 2 facetas x 2 K = 8, GeM 4, CLS 1.
    assert len(rows) == 2 * (8 + 4 + 1)
    assert all(0 <= r["R@1"] <= r["R@5"] <= r["R@10"] <= 100 for r in rows)
    # Sin 17 Places el vocabulario vuelve al de cada dataset (D5 con respaldo).
    assert {r["vocabulario"] for r in rows if r["agregacion"] == "vlad"} == {"map(gardens)", "map(baidu)"}
    vlad_dims = {r["dim"] for r in rows if r["agregacion"] == "vlad"}
    assert vlad_dims == {2 * 384, 4 * 384}
    with open(tmp_path / "res.csv") as f:
        assert len(list(csv.DictReader(f))) == len(rows)

    capsys.readouterr()
    rows2 = run(cfg)
    out = capsys.readouterr().out
    assert "descriptores desde la caché" in out and "todos los centros vienen de la caché" in out
    assert [r["R@1"] for r in rows2] == [r["R@1"] for r in rows]


def test_vocabulario_por_grupos_da_los_mismos_centros(tmp_path, synthetic_data):
    """facets_per_pass solo cambia cuántas facetas se juntan en RAM, no los centros."""
    import torch
    extra = "aggregations: [vlad]\nvocab: {mode: map, resize: '56x56', max_patches_per_image: 10}"
    centros = []
    for nombre, por_pasada in (("juntas", None), ("de_a_una", 1)):
        d = tmp_path / nombre
        d.mkdir()
        cfg = load_configs(_write_cfg(d, synthetic_data, extra))[0]
        cfg.vocab.facets_per_pass = por_pasada
        torch.manual_seed(0)   # los pesos aleatorios de ViT-S dependen del estado global
        run(cfg)
        files = sorted((d / "cache" / "vocab").glob("*.pt"))
        centros.append({f.name: torch.load(f) for f in files})
    assert centros[0].keys() == centros[1].keys() and len(centros[0]) == 2 * 4 * 2
    for k in centros[0]:
        assert torch.equal(centros[0][k], centros[1][k])


def test_vocabulario_por_dominio_con_17places(tmp_path, synthetic_data):
    from conftest import save_img
    for i in range(5):
        save_img(synthetic_data / "17places" / "ref" / f"{i}.jpg", 500 + i)
    cfg = load_configs(_write_cfg(tmp_path, synthetic_data, "aggregations: [vlad]"))[0]
    rows = run(cfg)
    assert {r["vocabulario"] for r in rows} == {"domain(baidu+gardens+17places)"}
    assert {r["imgs_vocabulario"] for r in rows} == {6 + 8 + 5}


def test_sweep_genera_una_corrida_por_combinacion(tmp_path, synthetic_data):
    cfgs = load_configs(_write_cfg(tmp_path, synthetic_data, 'sweep: {eval_resize.baidu: ["56x56", native]}'))
    assert [c.eval_resize["baidu"] for c in cfgs] == ["56x56", "native"]
    assert cfgs[0].name.endswith("[baidu=56x56]")


def test_sweep_en_lista_va_en_paralelo(tmp_path, synthetic_data):
    extra = ("sweep:\n"
             "  - {model: dinov2_vits14, layers: [8]}\n"
             "  - {model: dinov2_vitb14, layers: [9]}\n")
    cfgs = load_configs(_write_cfg(tmp_path, synthetic_data, extra))
    assert [(c.model, c.layers) for c in cfgs] == [("dinov2_vits14", [8]), ("dinov2_vitb14", [9])]
    assert cfgs[1].name.endswith("[model=dinov2_vitb14,layers=9]")


def test_clave_desconocida(tmp_path, synthetic_data):
    with pytest.raises(KeyError):
        load_configs(_write_cfg(tmp_path, synthetic_data, "capa_magica: 3"))
