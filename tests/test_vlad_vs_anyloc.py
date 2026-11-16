"""Verificación contra el VLAD del repositorio oficial de AnyLoc (decisión D11-A).

El pipeline nunca importa AnyLoc. Este test es lo único que lo usa, como
oráculo: con los mismos descriptores y los mismos centros, nuestro VLAD
vectorizado tiene que dar el mismo vector que la clase VLAD oficial.

Requiere un clon del repositorio oficial en la variable ANYLOC_REPO (o en
third_party/AnyLoc) y los paquetes einops y fast-pytorch-kmeans que usa ese
código. Si no están, el test se salta.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from conftest import ROOT
from vpr.vlad import vlad

repo = Path(os.environ.get("ANYLOC_REPO") or ROOT / "third_party" / "AnyLoc")
pytestmark = pytest.mark.skipif(not (repo / "demo" / "utilities.py").exists(),
                                reason="falta el clon oficial de AnyLoc (ANYLOC_REPO)")


def _official_vlad_class():
    pytest.importorskip("einops")
    pytest.importorskip("fast_pytorch_kmeans")
    spec = importlib.util.spec_from_file_location("anyloc_utilities", repo / "demo" / "utilities.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["anyloc_utilities"] = mod
    spec.loader.exec_module(mod)
    return mod.VLAD


@pytest.mark.parametrize("K,D,P", [(8, 64, 300), (32, 1536, 484)])
def test_mismo_vlad_que_el_original(tmp_path, K, D, P):
    VLAD = _official_vlad_class()
    g = torch.Generator().manual_seed(K)
    centers = F.normalize(torch.randn(K, D, generator=g), dim=1)
    images = [torch.randn(P, D, generator=g) for _ in range(3)]

    # La clase oficial lee los centros desde su caché si existe c_centers.pt,
    # así se le entregan exactamente los mismos centros que a la nuestra.
    torch.save(centers, tmp_path / "c_centers.pt")
    official = VLAD(K, desc_dim=D, intra_norm=True, norm_descs=True, dist_mode="cosine",
                    vlad_mode="hard", cache_dir=str(tmp_path))
    official.fit(None)
    expected = torch.stack([official.generate(x) for x in images])

    ours = vlad(torch.stack(images), centers)
    torch.testing.assert_close(ours, expected.float(), atol=1e-5, rtol=1e-4)
