import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vpr.kmeans import spherical_kmeans


def _clusters(K=5, D=16, n_per=200, noise=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = F.normalize(torch.randn(K, D, generator=g), dim=1)
    X = C.repeat_interleave(n_per, 0) + noise * torch.randn(K * n_per, D, generator=g)
    return F.normalize(X, dim=1), C


def test_recupera_clusters_separados():
    X, C = _clusters()
    res = spherical_kmeans(X, 5, n_init=3, seed=0)
    sims = res.centers @ C.T                       # [K, K]
    assert torch.all(sims.max(dim=1).values > 0.99)
    assert sorted(sims.argmax(dim=1).tolist()) == list(range(5))   # un centro por cluster real
    assert torch.allclose(res.centers.norm(dim=1), torch.ones(5), atol=1e-5)


def test_determinista_con_semilla():
    X, _ = _clusters(noise=0.4)
    a = spherical_kmeans(X, 6, seed=3).centers
    b = spherical_kmeans(X, 6, seed=3).centers
    assert torch.equal(a, b)


def test_no_peor_que_sklearn():
    """La inercia (en coseno) no debe ser peor que la de las etiquetas de sklearn."""
    sk = pytest.importorskip("sklearn.cluster")
    X, _ = _clusters(K=8, D=32, noise=0.6, seed=1)
    ours = spherical_kmeans(X, 8, n_init=5, seed=0).inertia
    labels = torch.from_numpy(sk.KMeans(8, n_init=5, random_state=0).fit(X.numpy()).labels_)
    C = F.normalize(torch.zeros(8, 32).index_add_(0, labels, X), dim=1)
    theirs = float((1 - (X * C[labels]).sum(1)).sum())
    assert ours <= theirs * 1.02


def test_float16_en_cpu_y_por_bloques():
    X, C = _clusters()
    res = spherical_kmeans(X.half(), 5, seed=0, chunk=97)
    assert torch.all((res.centers @ C.T).max(dim=1).values > 0.99)


def test_puntos_repetidos_sin_nan():
    X = F.normalize(torch.tensor([[1.0, 0], [0, 1.0], [1, 1.0]]), dim=1).repeat(10, 1)
    res = spherical_kmeans(X, 5, seed=0)
    assert not torch.isnan(res.centers).any()


def test_menos_puntos_que_clusters():
    with pytest.raises(ValueError):
        spherical_kmeans(torch.randn(3, 4), 5)
