import torch
import torch.nn.functional as F

from vpr.vlad import gem, vlad


def vlad_con_loops(x, C, intra_norm=True):
    """Implementación directa, parche por parche, para comparar."""
    x = F.normalize(x, dim=-1)
    out = []
    for img in x:
        V = torch.zeros_like(C)
        for p in img:
            k = int((C @ p).argmax())
            V[k] += p - C[k]
        if intra_norm:
            V = torch.stack([v / v.norm() if v.norm() > 0 else v for v in V])
        v = V.flatten()
        out.append(v / v.norm())
    return torch.stack(out)


def _data(B=3, P=20, D=8, K=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, P, D, generator=g), F.normalize(torch.randn(K, D, generator=g), dim=1)


def test_igual_a_version_con_loops():
    x, C = _data()
    torch.testing.assert_close(vlad(x, C), vlad_con_loops(x, C))
    torch.testing.assert_close(vlad(x, C, intra_norm=False), vlad_con_loops(x, C, intra_norm=False))


def test_lote_igual_a_imagen_por_imagen():
    x, C = _data(B=5)
    batch = vlad(x, C)
    single = torch.cat([vlad(x[i:i + 1], C) for i in range(5)])
    torch.testing.assert_close(batch, single)


def test_ejemplo_a_mano():
    # Dos centros en los ejes; dos parches caen en el primero y uno en el segundo.
    C = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    a, b, c = F.normalize(torch.tensor([[1.0, 0.2], [1.0, -0.4], [0.3, 1.0]]), dim=1)
    v1 = (a - C[0]) + (b - C[0])
    v2 = c - C[1]
    expected = torch.cat([v1 / v1.norm(), v2 / v2.norm()])
    expected = expected / expected.norm()
    torch.testing.assert_close(vlad(torch.stack([a, b, c])[None], C)[0], expected)


def test_cluster_vacio_queda_en_cero_y_norma_uno():
    C = torch.eye(3)
    x = torch.tensor([[[1.0, 0.1, 0.0], [0.9, 0.0, 0.1]]])       # todo cae en el cluster 0
    v = vlad(x, C).reshape(3, 3)
    assert torch.all(v[1:] == 0)
    assert torch.isclose(vlad(x, C).norm(), torch.tensor(1.0))


def test_potencia_cambia_el_descriptor():
    x, C = _data()
    assert not torch.allclose(vlad(x, C, power_norm=0.5), vlad(x, C))


def test_gem_forma_y_norma():
    x, _ = _data()
    g = gem(x)
    assert g.shape == (3, 8)
    assert torch.allclose(g.norm(dim=1), torch.ones(3))
