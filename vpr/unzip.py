"""Descompresión de zips de más de 4 GiB escritos sin ZIP64.

El formato zip guarda la posición de cada archivo en 32 bits. Un zip de más
de 4 GiB necesita la extensión ZIP64; si la herramienta que lo creó no la
escribió, las posiciones de los archivos ubicados después de los 4 GiB quedan
truncadas (módulo 2^32). El módulo `zipfile` de Python confía en esas
posiciones y falla con "Bad magic number for file header".

Aquí se corrige cada posición antes de extraer: se prueban la posición
leída y sus variantes desplazadas en múltiplos de 2^32, y se queda la que
apunta a una cabecera local con la firma "PK\\x03\\x04" y el mismo nombre de
archivo. La extracción sigue siendo la de `zipfile`, que comprueba el CRC de
cada archivo, así que un dato dañado se detecta igual.

Uso:
    python -m vpr.unzip data/descargas/IDL_dataset_cvpr17_3852.zip data/baidu
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import zipfile

LOCAL_MAGIC = b"PK\x03\x04"
WRAP = 1 << 32


def _header_matches(f, offset: int, name: bytes) -> bool:
    """True si en `offset` hay una cabecera local para el archivo `name`."""
    f.seek(offset)
    head = f.read(30)
    if len(head) < 30 or head[:4] != LOCAL_MAGIC:
        return False
    name_len = struct.unpack("<H", head[26:28])[0]
    return f.read(name_len) == name


def _raw_name(info: zipfile.ZipInfo) -> bytes:
    # zipfile decodifica con UTF-8 si el bit 11 está activo y si no con cp437,
    # que es biyectivo, así que se recuperan los bytes originales.
    return info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437")


def fix_offsets(zf: zipfile.ZipFile, path: str, wrap: int = WRAP) -> int:
    """Corrige `header_offset` de cada entrada. Devuelve cuántas se corrigieron."""
    size = os.path.getsize(path)
    fixed = 0
    with open(path, "rb") as f:
        for info in zf.infolist():
            name = _raw_name(info)
            low = info.header_offset % wrap
            candidates = [info.header_offset] + [low + k * wrap for k in range(size // wrap + 1)]
            for off in candidates:
                if 0 <= off < size and _header_matches(f, off, name):
                    break
            else:
                raise zipfile.BadZipFile(f"No se encontró la cabecera local de {info.filename}")
            if off != info.header_offset:
                info.header_offset = off
                fixed += 1
            # Python >= 3.12 detecta entradas solapadas con las posiciones que
            # leyó del índice. Con posiciones truncadas ese control es erróneo,
            # y el CRC ya protege contra datos dañados.
            info._end_offset = None
    return fixed


def extract(zip_path: str, dest: str, wrap: int = WRAP, verbose: bool = True) -> tuple[int, int]:
    """Extrae `zip_path` en `dest`. Devuelve (entradas, posiciones corregidas)."""
    with zipfile.ZipFile(zip_path) as zf:
        fixed = fix_offsets(zf, zip_path, wrap)
        infos = zf.infolist()
        if verbose:
            print(f"{zip_path}: {len(infos)} entradas, {os.path.getsize(zip_path)} bytes, "
                  f"{fixed} posiciones corregidas", flush=True)
        step = max(1, len(infos) // 10)
        for i, info in enumerate(infos, 1):
            zf.extract(info, dest)
            if verbose and (i % step == 0 or i == len(infos)):
                print(f"  {i}/{len(infos)}", flush=True)
    return len(infos), fixed


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extrae un zip, también si pasa de 4 GiB sin ZIP64")
    ap.add_argument("zip")
    ap.add_argument("dest")
    args = ap.parse_args(argv)
    try:
        extract(args.zip, args.dest)
    except zipfile.BadZipFile as e:
        sys.exit(f"Zip dañado: {e}")


if __name__ == "__main__":
    main()
