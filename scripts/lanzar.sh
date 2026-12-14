#!/usr/bin/env bash
# Lanza uno o más experimentos, uno detrás de otro, en una sesión de tmux.
# Van en serie porque ViT-g ocupa casi toda la GPU de 6 GB.
#
# Uso (desde la raíz del repo):
#   bash scripts/lanzar.sh configs/e1_reproduccion.yaml
#   bash scripts/lanzar.sh configs/e1_reproduccion.yaml configs/e2_capas.yaml --set batch_size=2
# Cada experimento deja su log en logs/<nombre>_<fecha>.log y una línea
# "FIN codigo=N" al terminar (0 = sin errores). El módulo sale del nombre del
# archivo: *_baselines.yaml corre vpr.baselines, *_rerank.yaml corre vpr.rerank y el resto vpr.run.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-$HOME/venvs/anyloc}

CFGS=()
SETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --set) SETS+=("--set" "$2"); shift 2 ;;
    *) CFGS+=("$1"); shift ;;
  esac
done
[ ${#CFGS[@]} -gt 0 ] || { echo "Falta al menos un archivo de configuración"; exit 1; }

mkdir -p logs
SESSION="anyloc-$(date +%m%d-%H%M)"
CMD="cd $(pwd) && export OMP_NUM_THREADS=1 && source $VENV/bin/activate"
for cfg in "${CFGS[@]}"; do
  [ -f "$cfg" ] || { echo "No existe $cfg"; exit 1; }
  log="logs/$(basename "$cfg" .yaml)_$(date +%Y%m%d_%H%M).log"
  case "$(basename "$cfg")" in
    *_baselines.yaml) MOD=vpr.baselines ;;
    *_rerank.yaml) MOD=vpr.rerank ;;
    *) MOD=vpr.run ;;
  esac
  CMD+=" ; python -m $MOD $(printf '%q ' "$cfg" "${SETS[@]}") > $log 2>&1 ; echo \"FIN codigo=\$?\" >> $log"
  echo ">> $cfg -> $log"
done
tmux new-session -d -s "$SESSION" "$CMD"
echo ">> Sesión tmux: $SESSION (ver con: tmux attach -t $SESSION, salir con Ctrl-b d)"
