#!/usr/bin/env bash
# Flujo completo en Gazebo con el Panther: grabar dos recorridos, armar el mapa,
# evaluar offline y localizar en vivo con el nodo, midiendo el error.
#
#   source ~/vpr_ws/env.sh
#   bash ros2/demo_sim.sh campus     # mapa de día con GNSS, consultas de noche
#   bash ros2/demo_sim.sh mine       # mapa con luminarias y pose del LiDAR, consultas a oscuras y con polvo
#
# Cada paso se salta si su salida ya existe, así que se puede retomar.
# Variables:
#   DATA=~/vpr_sim        carpeta de salida (rutas, mapas, resultados)
#   DEVICE=cuda           cuda | cpu (en CPU ViT-g tarda segundos por imagen)
#   MAP_SET="..."         cambios a la config del mapa, p. ej. "layer=35 num_clusters=32"
#   GUI=false             true para ver Gazebo en la parte en vivo
#   SLAM=kiss_icp         solo mina: kiss_icp | lio_sam (este hay que compilarlo, ver setup_ws.sh)
#   METHOD, VERIFIER      los del nodo en vivo (por defecto anyloc + xfeat-fundamental)
set -eo pipefail
FAMILY=${1:-campus}
REPO=${VPR_REPO:?"falta source ~/vpr_ws/env.sh"}
DATA=${DATA:-$HOME/vpr_sim}
DEVICE=${DEVICE:-cuda}
GUI=${GUI:-false}
METHOD=${METHOD:-anyloc}
VERIFIER=${VERIFIER:-xfeat-fundamental}
# Nada de la simulación sale de esta máquina: así el /panther/cmd_vel del
# seguidor de ruta nunca llega a un Panther real que esté en la misma red.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
set -m      # cada proceso en segundo plano en su grupo, para cerrarlo con SIGINT como Ctrl+C

if [ "$FAMILY" = "campus" ]; then
    REF=campus_day; QUERIES="campus_night"; SLAM_ARG=none
    # origen geográfico del mundo (make_world.py): así el GNSS da las coordenadas de Gazebo
    DB_POSE="pose_topic:=/fix pose_type:=fix origin_lat:=-33.4578 origin_lon:=-70.6631"
    ds_of() { echo campus_sim; }
elif [ "$FAMILY" = "mine" ]; then
    REF=mine; QUERIES="mine_dark mine_dust mine_dark_dust"; SLAM_ARG=${SLAM:-kiss_icp}
    POSE=$([ "$SLAM_ARG" = "lio_sam" ] && echo /lio_sam/mapping/odometry || echo /kiss_icp/odometry)
    DB_POSE="pose_topic:=$POSE pose_type:=odom"
    ds_of() { echo "mine_sim_${1#mine_}"; }
else
    echo "uso: $0 campus|mine"; exit 1
fi
mkdir -p "$DATA/maps" "$DATA/results"

stop() { kill -INT -- "-$1" 2> /dev/null || true; wait "$1" 2> /dev/null || true; }

record() {   # record <mundo> <carpeta> <split> <desplazamiento lateral> <slam> <argumentos de pose>
    if [ -f "$2/$3_poses.csv" ]; then echo "== $2/$3 ya existe"; return; fi
    echo "== grabando $1 en $2/$3"
    # shellcheck disable=SC2086
    ros2 launch vpr_ros map_recorder.launch.py out_dir:="$2" split:="$3" min_dist:=2.0 use_sim_time:=true $6 &
    local rec=$!
    ros2 launch anyloc_sim sim.launch.py world:="$1" gui:=false follow:=true lateral_offset:="$4" \
        cam_rate:=2.0 depth:=false slam:="$5" || true          # se cierra solo al completar la vuelta
    stop $rec
}

# 1. recorrido de referencia (el mapa) por el centro, con la pose del robot (GNSS o LiDAR)
REFDIR=$DATA/ref_$REF
record "$REF" "$REFDIR" db 0.0 "$SLAM_ARG" "$DB_POSE"

# 2. consultas desplazadas 1 m, con la pose verdadera para poder evaluar.
#    Cada dataset comparte la base del recorrido de referencia.
for q in $QUERIES; do
    D=$DATA/$(ds_of "$q")
    mkdir -p "$D"
    [ -e "$D/db" ] || ln -s "$REFDIR/db" "$D/db"
    cp "$REFDIR/db_poses.csv" "$D/db_poses.csv"
    record "$q" "$D" query 1.0 none "pose_topic:=/sim/ground_truth pose_type:=odom"
done

# 3. mapa con todos los métodos (una vez, con la base de referencia)
FIRST=$DATA/$(ds_of "${QUERIES%% *}")
MAP=$DATA/maps/$FAMILY.pt
SETS=(--set "device=$DEVICE")
for kv in ${MAP_SET:-}; do SETS+=(--set "$kv"); done
[ -f "$MAP" ] || python -m vpr.localizer build --route "$FIRST" --out "$MAP" "${SETS[@]}"

# 4. evaluación offline con el mismo código del nodo (Recall@N con la pose verdadera, radio 5 m)
for q in $QUERIES; do
    D=$DATA/$(ds_of "$q")
    for mv in "anyloc none" "anyloc xfeat-fundamental" "anyloc sift-semejanza" "cls none" \
              "vlad-sift none" "vlad-sift sift-semejanza" "bovw none" "bovw sift-semejanza"; do
        set -- $mv
        python -m vpr.localizer eval --map "$MAP" --route "$D" --method "$1" --verifier "$2" --device "$DEVICE" \
            | tee -a "$DATA/results/offline_$(basename "$D").jsonl"
    done
done

# 5. en vivo: el Panther recorre la primera condición de consulta, el nodo localiza
#    cada 2 s y live_eval mide el error contra la pose verdadera
Q=${QUERIES%% *}
echo "== localización en vivo en $Q (Ctrl+C para terminar antes)"
ros2 launch vpr_ros place_recognition.launch.py map_file:="$MAP" method:="$METHOD" verifier:="$VERIFIER" \
    device:="$DEVICE" rate_hz:=0.5 use_sim_time:=true > "$DATA/results/live_node_$Q.log" 2>&1 &
NODE=$!
ros2 run anyloc_sim live_eval --ros-args -p out:="$DATA/results/live_eval_$Q.csv" -p use_sim_time:=true &
EVAL=$!
sleep 20    # el nodo carga DINOv2 y el mapa antes de que el robot parta
ros2 launch anyloc_sim sim.launch.py world:="$Q" gui:="$GUI" follow:=true lateral_offset:=1.0 slam:=none || true
stop $EVAL
stop $NODE
echo "Resultados en $DATA/results (offline_*.jsonl, live_eval_$Q.csv, live_node_$Q.log)"
