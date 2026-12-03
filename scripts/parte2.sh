#!/usr/bin/env bash
# Corre toda la parte 2 en el PC del AMTC, en orden y sin intervención, dentro
# de una sesión de tmux. Se puede cerrar la terminal y la sesión gráfica
# (con `loginctl enable-linger`, ver ros2/README.md).
#
#   datos -> tests -> bench -> E12 (GPU) y E10 (CPU) en paralelo -> E11 -> tablas
#   -> demo de Gazebo (solo si ~/vpr_ws/env.sh existe, es decir, si ya se corrió ros2/setup_ws.sh)
#   -> ~/parte2_resultados.tar.gz con results/, logs/ y ~/vpr_sim/results
#
# Uso (desde la raíz del repo):  bash scripts/parte2.sh
# Avance:  cat logs/parte2_estado.txt    (una línea por paso, con su código de salida)
#          tail -n 5 logs/<paso>_*.log
# Si un paso falla se anota y se sigue con el siguiente. E11 usa los rankings que haya.
# Mientras corre, el PC no se suspende por inactividad (systemd-inhibit).
cd "$(dirname "$0")/.."
REPO=$(pwd)
VENV=${VENV:-$HOME/venvs/anyloc}

if [ -z "${PARTE2_INNER:-}" ]; then
    command -v tmux > /dev/null || { echo "Falta tmux"; exit 1; }
    if tmux has-session -t parte2 2> /dev/null; then
        echo "Ya hay una sesión tmux 'parte2' (tmux attach -t parte2). Si terminó, cerrarla con: tmux kill-session -t parte2"
        exit 1
    fi
    INNER="env PARTE2_INNER=1 VENV=$VENV bash $REPO/scripts/parte2.sh"
    # systemd-inhibit solo si deja tomar el bloqueo (si no, se corre igual, sin él)
    if systemd-inhibit --what=sleep:idle --who=EL7008 --why=prueba true 2> /dev/null; then
        INNER="systemd-inhibit --what=sleep:idle --who=EL7008 --why='experimentos de la parte 2' $INNER"
    fi
    tmux new-session -d -s parte2 "$INNER"
    echo ">> Corriendo en la sesión tmux 'parte2'. Avance: cat $REPO/logs/parte2_estado.txt"
    exit 0
fi

# ------------------------------------------------------------------ dentro de tmux
set -u
mkdir -p logs
STAMP=$(date +%Y%m%d_%H%M)
ESTADO=logs/parte2_estado.txt
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1

paso() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$ESTADO"; }

corre() {   # corre NOMBRE comando...: deja logs/NOMBRE_<fecha>.log y una línea en el estado
    local name=$1 log="logs/$1_$STAMP.log"
    shift
    paso "inicio $name ($log)"
    "$@" > "$log" 2>&1
    local code=$?
    echo "FIN codigo=$code" >> "$log"
    paso "fin $name codigo=$code"
    return 0
}

paso "=== parte 2, commit $(git rev-parse --short HEAD 2> /dev/null || echo sin-git)"
corre datos bash scripts/descargar_datos.sh
corre tests env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
corre bench python -m vpr.bench configs/e12_panther.yaml
# E12 usa la GPU y E10 la CPU, así que van a la vez. E10 con 4 hilos para el k-means.
corre e12 python -m vpr.run configs/e12_panther.yaml &
P12=$!
corre e10 env OMP_NUM_THREADS=4 python -m vpr.baselines configs/e10_baselines.yaml &
P10=$!
wait $P12 $P10
corre e11 python -m vpr.rerank configs/e11_rerank.yaml
corre tablas sh -c "python -m vpr.report results/resultados.csv --rerank results/rerank.csv > results/tablas.md"
if [ -f "$HOME/vpr_ws/env.sh" ]; then
    # env.sh de ROS usa variables sin definir; la demo corre en su propio bash
    # sin pantalla: Gazebo usa EGL (--headless-rendering) y no debe buscar la sesión gráfica cerrada
    corre demo env -u DISPLAY -u WAYLAND_DISPLAY bash -c "source $HOME/vpr_ws/env.sh && bash $REPO/ros2/demo_sim.sh campus"
else
    paso "demo omitida: falta ~/vpr_ws/env.sh (correr bash ros2/setup_ws.sh y después bash ros2/demo_sim.sh campus)"
fi
tar -czf "$HOME/parte2_resultados.tar.gz" results logs $(ls -d "$HOME/vpr_sim/results" 2> /dev/null) 2> /dev/null
paso "=== terminado: $HOME/parte2_resultados.tar.gz"
