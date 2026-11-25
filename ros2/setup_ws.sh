#!/usr/bin/env bash
# Arma el workspace de ROS 2 para el nodo de reconocimiento de lugares (y la
# simulación). No usa sudo ni toca el Python del sistema: si falta un paquete
# de apt, imprime la línea para instalarlo y se detiene.
#
# Uso, desde la raíz del repo:
#   bash ros2/setup_ws.sh                 # PC del AMTC: vpr_ros + simulación (Gazebo Harmonic)
#   SIM=0 bash ros2/setup_ws.sh           # Jetson: solo vpr_ros
# Variables:
#   WS=~/vpr_ws          dónde queda el workspace (src/ con enlaces al repo, build/, install/)
#   VENV=$WS/.venv       entorno de Python con torch; ve los paquetes de ROS (--system-site-packages)
#   TORCH_INDEX=...      índice de pip para torch, p. ej. https://download.pytorch.org/whl/cu126
#                        (vacío = el torch de PyPI; ver ros2/README.md para la Jetson)
#   WITH_LIO_SAM=1       además clona y compila LIO-SAM con el parche para Jazzy (solo mina)
#
# Al final deja $WS/env.sh: `source ~/vpr_ws/env.sh` en cada terminal.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WS=${WS:-$HOME/vpr_ws}
VENV=${VENV:-$WS/.venv}
SIM=${SIM:-1}
ROS=/opt/ros/jazzy

[ -f "$ROS/setup.bash" ] || { echo "No está ROS 2 Jazzy en $ROS. Ver ros2/README.md."; exit 1; }

# ---------------------------------------------------------------- paquetes de apt
need="python3-venv python3-colcon-common-extensions ros-jazzy-rclpy ros-jazzy-std-srvs ros-jazzy-sensor-msgs \
ros-jazzy-nav-msgs ros-jazzy-geometry-msgs ros-jazzy-rqt-image-view"
[ "$SIM" = "1" ] && need="$need ros-jazzy-ros-gz ros-jazzy-rosbag2-storage-mcap ros-jazzy-sensor-msgs-py \
ros-jazzy-teleop-twist-keyboard python3-scipy"
[ "${WITH_LIO_SAM:-0}" = "1" ] && need="$need ros-jazzy-gtsam ros-jazzy-pcl-ros ros-jazzy-pcl-conversions \
ros-jazzy-pcl-msgs ros-jazzy-cv-bridge ros-jazzy-tf2-eigen ros-jazzy-tf2-sensor-msgs ros-jazzy-tf2-geometry-msgs \
ros-jazzy-rosidl-default-generators ros-jazzy-visualization-msgs libpcl-dev libopencv-dev"
missing=""
for p in $need; do dpkg -s "$p" > /dev/null 2>&1 || missing="$missing $p"; done
if [ -n "$missing" ]; then
    echo "Faltan paquetes de apt. Instalarlos con esta línea y volver a correr el script:"
    echo
    echo "sudo apt-get install -y$missing"
    exit 1
fi

# ---------------------------------------------------------------- entorno de Python
# --system-site-packages para ver rclpy y los mensajes. numpy < 2 porque los
# módulos compilados de ROS Jazzy (mensajes, cv_bridge) se construyeron con
# numpy 1.x, y OpenCV < 4.12 porque desde la 4.12 pide numpy 2.
echo "== entorno de Python en $VENV"
[ -x "$VENV/bin/python" ] || /usr/bin/python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
if ! "$VENV/bin/python" -c "import torch" 2> /dev/null; then
    echo "== instalando torch (unos GB la primera vez)"
    if [ -n "${TORCH_INDEX:-}" ]; then
        "$VENV/bin/pip" install torch --index-url "$TORCH_INDEX"
    else
        "$VENV/bin/pip" install torch
    fi
fi
"$VENV/bin/pip" install --quiet "numpy<2" "opencv-python-headless>=4.8,<4.12" "pillow>=10" "pyyaml>=6" "tqdm>=4.60"
if [ "$SIM" = "1" ]; then "$VENV/bin/pip" install --quiet kiss-icp || echo "kiss-icp no se instaló (solo hace falta en la mina)"; fi

# ---------------------------------------------------------------- DINOv2 y XFeat en los commits fijados
if [ ! -f "$REPO/third_party/dinov2/hubconf.py" ] || [ ! -f "$REPO/third_party/accelerated_features/hubconf.py" ]; then
    echo "== clonando DINOv2 y XFeat (scripts/setup_env.sh sin crear otro entorno)"
    mkdir -p "$REPO/third_party"
    clone_at() {
        [ -d "$2/.git" ] || git clone --quiet "$1" "$2"
        git -C "$2" checkout --quiet "$3" 2> /dev/null || { git -C "$2" fetch --quiet origin; git -C "$2" checkout --quiet "$3"; }
    }
    clone_at https://github.com/facebookresearch/dinov2.git "$REPO/third_party/dinov2" 7764ea0f912e53c92e82eb78a2a1631e92725fc8
    clone_at https://github.com/verlab/accelerated_features.git "$REPO/third_party/accelerated_features" \
        e92685f57f8318b18725c5c8c0bd28c7fe188d9a
fi

# ---------------------------------------------------------------- workspace
mkdir -p "$WS/src"
ln -sfn "$REPO/ros2/vpr_ros" "$WS/src/vpr_ros"
if [ "$SIM" = "1" ]; then ln -sfn "$REPO/ros2/anyloc_sim" "$WS/src/anyloc_sim"; else rm -f "$WS/src/anyloc_sim"; fi
if [ "${WITH_LIO_SAM:-0}" = "1" ] && [ ! -d "$WS/src/LIO-SAM" ]; then
    git clone -b ros2 https://github.com/TixiaoShan/LIO-SAM.git "$WS/src/LIO-SAM"
    git -C "$WS/src/LIO-SAM" checkout 08af3f32f01725372d4269838dc44c19c6d9e76b
    git -C "$WS/src/LIO-SAM" apply "$REPO/ros2/third_party/lio_sam_jazzy.patch"
fi
echo "== colcon build"
(
    set +u                                  # los setup.bash de ROS usan variables sin definir
    source "$ROS/setup.bash"
    cd "$WS"
    colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
)

SITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cat > "$WS/env.sh" << EOF
# source $WS/env.sh   (en cada terminal)
source $ROS/setup.bash
source $WS/install/setup.bash
# Los nodos corren con el Python del sistema; se les agrega torch y compañía del
# entorno y el paquete vpr del repo.
export PYTHONPATH="$REPO:$SITE:\$PYTHONPATH"
export PATH="$VENV/bin:\$PATH"
export VPR_REPO="$REPO"
export DINOV2_REPO="$REPO/third_party/dinov2"
export XFEAT_REPO="$REPO/third_party/accelerated_features"
EOF
echo
"$VENV/bin/python" - << 'PYEOF'
import torch
ok = torch.cuda.is_available()
print(">> torch", torch.__version__, "| CUDA:", ok, "|", torch.cuda.get_device_name(0) if ok else "sin GPU")
PYEOF
echo "Listo. En cada terminal: source $WS/env.sh"
