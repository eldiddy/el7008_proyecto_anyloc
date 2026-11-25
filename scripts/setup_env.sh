#!/usr/bin/env bash
# Crea el entorno virtual, instala dependencias y clona DINOv2 y XFeat en
# commits fijados. No toca el Python del sistema, ROS ni Docker.
#
# Uso (desde la raíz del repo):
#   bash scripts/setup_env.sh
# Variables opcionales:
#   VENV=~/venvs/anyloc   dónde crear el entorno
#   DEV=1                 instala también lo necesario para los tests (por defecto sí)
#   WITH_ANYLOC=1         clona AnyLoc oficial, solo para el test de VLAD (por defecto sí)
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=${VENV:-$HOME/venvs/anyloc}
PY=${PYTHON:-python3}
DINOV2_COMMIT=7764ea0f912e53c92e82eb78a2a1631e92725fc8
ANYLOC_COMMIT=a9fda68c55083f765b019df148a1b67614f90ee2
XFEAT_COMMIT=e92685f57f8318b18725c5c8c0bd28c7fe188d9a   # trae los pesos en weights/xfeat.pt

if [ ! -x "$VENV/bin/python" ]; then
  echo ">> Creando entorno en $VENV"
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/pip" install --quiet --upgrade pip
echo ">> Instalando dependencias (torch pesa ~2-3 GB la primera vez)"
"$VENV/bin/pip" install -r requirements.txt
if [ "${DEV:-1}" = "1" ]; then
  "$VENV/bin/pip" install -r requirements-dev.txt
fi

clone_at() {   # clone_at URL CARPETA COMMIT
  local url=$1 dir=$2 commit=$3
  # Un enlace simbólico roto (p. ej. copiado desde otra máquina) se reemplaza.
  if [ -L "$dir" ] && [ ! -e "$dir" ]; then rm "$dir"; fi
  if [ ! -d "$dir/.git" ]; then git clone --quiet "$url" "$dir"; fi
  git -C "$dir" checkout --quiet "$commit" 2>/dev/null || {
    git -C "$dir" fetch --quiet origin
    git -C "$dir" checkout --quiet "$commit"
  }
  echo ">> $dir en $(git -C "$dir" rev-parse --short HEAD)"
}
mkdir -p third_party
clone_at https://github.com/facebookresearch/dinov2.git third_party/dinov2 "$DINOV2_COMMIT"
clone_at https://github.com/verlab/accelerated_features.git third_party/accelerated_features "$XFEAT_COMMIT"
if [ "${WITH_ANYLOC:-1}" = "1" ]; then
  clone_at https://github.com/AnyLoc/AnyLoc.git third_party/AnyLoc "$ANYLOC_COMMIT"
fi

"$VENV/bin/python" - <<'PYEOF'
import torch
print(">> torch", torch.__version__, "| CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f">> GPU {p.name}, {p.total_memory / 1e9:.1f} GB, capacidad {p.major}.{p.minor}")
else:
    print(">> OJO: torch no ve la GPU. Pegarle a Claude la salida de 'nvidia-smi' y de esta línea.")
PYEOF
