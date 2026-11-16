import numpy as np
import pytest
import torch

from vpr.retrieval import recall_at, topk


def test_topk_por_coseno():
    db = torch.tensor([[1.0, 0], [0, 1.0], [1, 1.0]])
    q = torch.tensor([[2.0, 0.1], [0.1, 3.0]])
    idx, sim = topk(db, q, 2)
    assert idx.tolist() == [[0, 2], [1, 2]]
    assert np.all(np.diff(sim, axis=1) <= 0)


def test_recall_cuenta_consultas_sin_positivos_como_error():
    idx = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]])
    pos = [np.array([0]), np.array([0]), np.array([], dtype=int)]
    r = recall_at(idx, pos, [1, 3])
    assert r[1] == pytest.approx(100 / 3)
    assert r[3] == pytest.approx(200 / 3)
