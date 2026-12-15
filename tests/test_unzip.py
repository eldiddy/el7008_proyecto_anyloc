"""El extractor recupera un zip cuyas posiciones quedaron truncadas.

Un zip real de más de 4 GiB no cabe en un test, así que se simula el mismo
defecto con un módulo pequeño: se arma un zip normal y se reescriben las
posiciones del índice central (y la del propio índice) módulo M.
"""
import io
import os
import struct
import zipfile

import pytest

from vpr.unzip import extract

M = 512


def _truncated_zip(path):
    files = {f"img/{i}.bin": os.urandom(300) for i in range(3)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    raw = bytearray(buf.getvalue())
    eocd = raw.rfind(b"PK\x05\x06")
    n, cd_size, cd_off = struct.unpack("<HII", raw[eocd + 10:eocd + 20])
    assert cd_off > M                     # el índice queda "después del límite"
    p = cd_off
    for _ in range(n):                    # entradas del índice central
        name_len, extra_len, comm_len = struct.unpack("<HHH", raw[p + 28:p + 34])
        off = struct.unpack("<I", raw[p + 42:p + 46])[0]
        raw[p + 42:p + 46] = struct.pack("<I", off % M)
        p += 46 + name_len + extra_len + comm_len
    raw[eocd + 16:eocd + 20] = struct.pack("<I", cd_off % M)
    path.write_bytes(bytes(raw))
    return files


def test_zipfile_falla_y_el_extractor_no(tmp_path):
    z = tmp_path / "trunc.zip"
    files = _truncated_zip(z)
    with pytest.raises(zipfile.BadZipFile):          # el error visto con el zip real
        zipfile.ZipFile(z).extractall(tmp_path / "plain")
    n, fixed = extract(str(z), str(tmp_path / "out"), wrap=M, verbose=False)
    assert n == 3 and fixed >= 1
    for name, data in files.items():
        assert (tmp_path / "out" / name).read_bytes() == data


def test_zip_normal_no_cambia(tmp_path):
    z = tmp_path / "ok.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.txt", "hola")
    n, fixed = extract(str(z), str(tmp_path / "out"), verbose=False)
    assert (n, fixed) == (1, 0)
    assert (tmp_path / "out" / "a.txt").read_text() == "hola"
