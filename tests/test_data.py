import numpy as np
import torch

from vpr.data import Resize, iter_batches, load_baidu, load_gardens, positives_by_frame, preprocess, read_camera_center


def test_positivos_por_cuadro():
    pos = positives_by_frame(5, 5, 2)
    assert pos[0].tolist() == [0, 1, 2]
    assert pos[2].tolist() == [0, 1, 2, 3, 4]
    assert pos[4].tolist() == [2, 3, 4]


def test_gardens_usa_dia_derecha_y_noche_derecha(synthetic_data):
    ds = load_gardens(synthetic_data / "gardens")
    assert ds.n_db == ds.n_q == 8
    assert all("day_right" in p for p in ds.db_paths)
    assert all("night_right" in p for p in ds.q_paths)
    assert ds.db_paths[3].endswith("Image003.jpg")      # orden natural
    assert ds.positives[0].tolist() == [0, 1, 2]


def test_baidu_positivos_a_10_metros(synthetic_data):
    ds = load_baidu(synthetic_data / "baidu", radius=10.0)
    # Base en x = 0, 5, 10, ..., 25 (y=0); consultas en x = 0, 7, 14, 21 (y=3).
    db = np.array([[i * 5.0, 0, 1] for i in range(6)])
    for i, pos in enumerate(ds.positives):
        q = np.array([i * 7.0, 3, 1])
        expected = np.flatnonzero(np.linalg.norm(db - q, axis=1) <= 10.0)
        assert pos.tolist() == expected.tolist()


def test_lectura_camera(tmp_path):
    from conftest import make_camera_file
    f = tmp_path / "a.camera"
    make_camera_file(f, (1.5, -2.0, 3.25))
    assert np.allclose(read_camera_center(f), [1.5, -2.0, 3.25])


def test_resize_y_recorte_a_multiplo_de_14(synthetic_data):
    p = next((synthetic_data / "gardens").rglob("*.jpg"))          # 84 x 56
    assert preprocess(str(p), Resize("native")).shape == (3, 56, 84)
    assert preprocess(str(p), Resize("320x320")).shape == (3, 308, 308)
    assert preprocess(str(p), Resize("480x640")).shape == (3, 476, 630)
    x = preprocess(str(p), Resize("short:112"))                     # 168 x 112
    assert x.shape == (3, 112, 168)


def test_normalizacion_imagenet(tmp_path):
    from PIL import Image
    p = tmp_path / "gris.png"
    Image.fromarray(np.full((28, 28, 3), 255, np.uint8)).save(p)
    x = preprocess(str(p), Resize("native"))
    assert torch.allclose(x[:, 0, 0], torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]))


def test_lotes_respetan_orden_y_tamano(synthetic_data):
    ds = load_baidu(synthetic_data / "baidu")
    paths = ds.db_paths + ds.q_paths
    seen = []
    for x, idx in iter_batches(paths, Resize("native"), batch_size=4, num_workers=0):
        assert x.shape[0] == len(idx) <= 4
        seen += idx
    assert seen == list(range(len(paths)))
