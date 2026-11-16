"""El forward manual tiene que dar exactamente lo mismo que la red original.

Se compara contra tres referencias que no pasan por nuestro código:
- get_intermediate_layers de DINOv2 para la salida de un bloque (faceta token),
- un hook sobre attn.qkv, que es como lo hace el original, para query/key/value,
- forward_features de DINOv2 para el token CLS final.
"""
import copy

import pytest
import torch

from conftest import needs_dinov2
from vpr.backbone import FacetExtractor, FacetKey

pytestmark = needs_dinov2


def _img(h=56, w=84, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, h, w, generator=g)


def test_faceta_token_igual_a_get_intermediate_layers(small_vit):
    ref = copy.deepcopy(small_vit)
    x = _img()
    ext = FacetExtractor(small_vit, [FacetKey(7, "token")])
    out = ext(x)[FacetKey(7, "token")]
    expected = ref.get_intermediate_layers(x, n=[7], norm=False)[0]
    assert out.shape == expected.shape == (2, 4 * 6, 384)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("facet,j", [("query", 0), ("key", 1), ("value", 2)])
def test_facetas_qkv_igual_a_hook(small_vit, facet, j):
    ref = copy.deepcopy(small_vit)
    captured = {}
    h = ref.blocks[5].attn.qkv.register_forward_hook(lambda m, i, o: captured.setdefault("qkv", o))
    x = _img(seed=1)
    with torch.no_grad():
        ref(x)
    h.remove()
    D = 384
    expected = captured["qkv"][:, 1:, j * D:(j + 1) * D]          # sin el token CLS
    out = FacetExtractor(small_vit, [FacetKey(5, facet)])(x)[FacetKey(5, facet)]
    torch.testing.assert_close(out, expected)


def test_cls_igual_a_forward_features(small_vit):
    ref = copy.deepcopy(small_vit)
    x = _img(seed=2)
    with torch.no_grad():
        expected = ref.forward_features(x)["x_norm_clstoken"]
    out = FacetExtractor(small_vit, [FacetKey(3, "value")], need_cls=True)(x)["cls"]
    torch.testing.assert_close(out, expected)


def test_forward_truncado_y_varias_capas_en_una_pasada(small_vit):
    ref = copy.deepcopy(small_vit)
    keys = [FacetKey(2, "value"), FacetKey(6, "key"), FacetKey(6, "token")]
    ext = FacetExtractor(small_vit, keys)
    assert len(ext.blocks) == 7                      # se detiene en el bloque 6
    x = _img(seed=3)
    out = ext(x)
    for k in keys:
        single = FacetExtractor(copy.deepcopy(ref), [k])(x)[k]
        torch.testing.assert_close(out[k], single)


def test_faceta_desconocida(small_vit):
    with pytest.raises(ValueError):
        FacetExtractor(small_vit, [FacetKey(1, "atencion")])


def test_capa_fuera_de_rango(small_vit):
    with pytest.raises(ValueError):
        FacetExtractor(small_vit, [FacetKey(12, "value")])     # ViT-S tiene bloques 0..11
