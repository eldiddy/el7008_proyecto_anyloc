#!/usr/bin/env bash
# Descarga Gardens Point Walking y Baidu Mall a data/ y los descomprime.
# 17 Places (solo para el vocabulario por dominio) se baja aparte: ver la sección "Datos" del README.
#
# Uso (desde la raíz del repo):  bash scripts/descargar_datos.sh
# Se puede cortar y volver a lanzar: retoma la descarga y salta lo que ya está.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venvs/anyloc/bin/python}
mkdir -p data/descargas

GARDENS_URL="https://zenodo.org/records/4590133/files/GardensPointWalking.zip?download=1"
GARDENS_MD5=1284fe9747dd5cb3e6c3358b37ae361f        # publicado en el registro de Zenodo
BAIDU_URL="https://www.dropbox.com/s/4mksiwkxb7t4a8a/IDL_dataset_cvpr17_3852.zip?dl=1"

descargar() {   # descargar URL ARCHIVO
  if [ -s "$2" ]; then echo ">> Ya estaba $2"; return; fi
  echo ">> Descargando $2"
  if [ -t 2 ]; then
    wget -q --show-progress -c -O "$2.part" "$1"
  else   # sin terminal (notebooks, logs): una línea de avance cada 32 MB
    wget -q --show-progress --progress=dot:giga -c -O "$2.part" "$1"
  fi
  mv "$2.part" "$2"
}

descomprimir() {   # descomprimir ZIP CARPETA
  if [ -f "$2/.listo" ]; then echo ">> Ya estaba descomprimido $2"; return; fi
  echo ">> Descomprimiendo en $2"
  mkdir -p "$2"
  "$PY" -m vpr.unzip "$1" "$2"     # tolera zips de más de 4 GiB sin ZIP64 (Baidu)
  touch "$2/.listo"
}

# Gardens Point Walking (32 MB, CC BY 4.0)
descargar "$GARDENS_URL" data/descargas/GardensPointWalking.zip
echo "$GARDENS_MD5  data/descargas/GardensPointWalking.zip" | md5sum -c -
descomprimir data/descargas/GardensPointWalking.zip data/gardens

# Baidu Mall (~4 GB)
descargar "$BAIDU_URL" data/descargas/IDL_dataset_cvpr17_3852.zip
descomprimir data/descargas/IDL_dataset_cvpr17_3852.zip data/baidu

echo ">> Revisión de los datos:"
"$PY" -m vpr.data data
echo ">> Los .zip quedan en data/descargas; se pueden borrar si falta disco."
