# anyloc_sim · Panther simulado en Gazebo para probar AnyLoc

Sustituto del robot para probar todo el flujo del proyecto sin el Panther: grabar dos recorridos,
armar la ruta propia, construir el mapa y localizar en vivo con el nodo de `vpr_ros`. Hay dos
familias de mundos: una calle de campus (día y noche, con GNSS) y una mina subterránea (oscura,
con polvo y sin GNSS, donde la pose sale del LiDAR).

Requiere ROS 2 Jazzy y Gazebo Harmonic (`ros-jazzy-ros-gz`). Se instala con `ros2/setup_ws.sh` (ver
`ros2/README.md`). El paquete viene del código de octubre del proyecto. Lo único que cambió es que
`live_eval` lee el resultado del nodo nuevo (`/place_recognition/result`).

## Qué hay

| Archivo | Qué hace |
|---|---|
| `anyloc_sim/make_panther.py` | SDF del Husarion Panther con sus sensores (ver abajo) |
| `anyloc_sim/make_world.py` | Mundo campus: calle rectangular de 60 × 30 m con edificios, día y noche |
| `anyloc_sim/make_mine.py` | Mundo mina: circuito de galerías de 80 × 40 m, cuatro variantes de luz y polvo |
| `anyloc_sim/route_follower.py` | Recorre el circuito una vez (*pure pursuit*) y se detiene |
| `anyloc_sim/lidar_odometry.py` | Odometría LiDAR con KISS-ICP, pose sin GNSS |
| `anyloc_sim/live_eval.py` | Mide en vivo el error del nodo de localización contra el simulador |
| `config/bridge.yaml` | Puente Gazebo ↔ ROS 2 con los nombres de tópicos del robot real |
| `config/lio_sam_sim.yaml` | LIO-SAM para el Ouster + IMU simulados, sin GNSS |
| `launch/sim.launch.py` | Gazebo + Panther + puente (+ seguidor, SLAM y, si se pide, un bag) |
| `launch/slam.launch.py` | LIO-SAM |
| `models/panther/meshes/` | Mallas oficiales del Panther, la ZED X y el Ouster (ver `models/panther/NOTICE.md`) |

## El robot

Es el Panther con las mallas, dimensiones y masas de la descripción oficial de Husarion. En vez de
`ros2_control` se usa el plugin DiffDrive de Gazebo sobre las cuatro ruedas, que basta para seguir la
ruta. **`/panther/cmd_vel` es la única entrada de movimiento**, igual que en el robot real.

| Perfil | Sensores | Cuándo |
|---|---|---|
| `vpr` | ZED X frontal (izquierda, derecha, profundidad, IMU) y GNSS en `/fix` | campus (R3: "Panther con Zed") |
| `full` | lo anterior + ZED X trasera + Ouster OS1-32 con su IMU | mina (plataforma del enunciado: "Panther + Zed x 2 + Ouster") |

Con `sensors:=auto` (por defecto) se elige `vpr` en el campus y `full` en la mina. Bajo tierra el robot
no lleva GNSS y enciende cuatro focos LED sobre los mástiles de las cámaras.

Tópicos publicados (los mismos nombres que el wrapper de la ZED y el driver de Ouster):
`/zed/zed_node/{left,right}/image_rect_color`, `.../camera_info`, `/zed/zed_node/depth/depth_registered`,
`/zed/zed_node/imu/data`, `/fix`, `/ouster/points`, `/ouster/imu`, `/zed_rear/zed_node/left/image_rect_color`,
`/panther/odometry/wheels` y, solo en simulación, `/sim/ground_truth` (pose verdadera) y `/clock`.

**Seguridad.** `sim.launch.py` fija `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, así nada de la
simulación sale de la máquina. Además el seguidor de ruta solo publica después de recibir
`/sim/ground_truth`, que no existe en el robot real. Gazebo corre en su propia partición
(`GZ_PARTITION`). Para tener dos simulaciones abiertas a la vez en el mismo PC hay que darle a cada
terminal un `ROS_DOMAIN_ID` distinto; si no, las dos comparten `/clock` y `/panther/cmd_vel` y las rutas
grabadas quedan mezcladas. `demo_sim.sh` también fija `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` para el
grabador y el nodo.

## Los mundos

**Campus** (`campus_day`, `campus_night`). Calle cerrada con fachadas de texturas procedurales y un
código grande en cada edificio. El tramo norte recorrido hacia el oeste repite a propósito las
fachadas del tramo sur recorrido hacia el este (aliasing perceptual controlado). De noche no hay sol
y solo alumbran los faroles.

**Mina** (`mine`, `mine_dark`, `mine_dust`, `mine_dark_dust`). Galerías de 5 × 4,5 m con paredes de
roca y shotcrete con malla y pernos, bloques de roca que sobresalen, ducto de ventilación, tuberías,
bandeja de cables, estocadas ciegas con letreros, una galería transversal, un LHD, un refugio y una
subestación. Las pocas texturas se repiten como en una mina real. Variantes:

| Mundo | Luminarias de la mina | Polvo | Uso |
|---|---|---|---|
| `mine` | sí | no | recorrido de referencia (mapa) |
| `mine_dark` | no, solo focos del robot | no | consultas |
| `mine_dust` | sí | sí | consultas |
| `mine_dark_dust` | no | sí | consultas, la peor condición |

El polvo usa el sistema de partículas de Gazebo en tres tramos de 20 m del circuito (~4500 partículas
por tramo). Cada partícula tiene un núcleo opaco, que se ve como una mota, y un halo tenue que forma
el velo. Las partículas se ven en las cámaras y dispersan los rayos del LiDAR y de la profundidad
(`particle_scatter_ratio`).

Las paredes rugosas no son solo estética: con paredes planas el LiDAR no tiene nada que fije la
posición a lo largo de la galería y tanto LIO-SAM como KISS-ICP "patinaban" (degeneración típica de
túneles con shotcrete liso).

## Pose sin GNSS en la mina

`slam:=kiss_icp` usa KISS-ICP (Vizzo et al., RA-L 2023), que solo necesita `pip install kiss-icp` y publica
`/kiss_icp/odometry`. No usa IMU ni cierra lazos, así que deriva más que LIO-SAM.

`slam:=lio_sam` lanza LIO-SAM (Shan et al., IROS 2020) con el Ouster y su IMU, sin GNSS, y publica
`/lio_sam/mapping/odometry`. LIO-SAM no trae paquete para Jazzy: `ros2/setup_ws.sh` con `WITH_LIO_SAM=1` clona
la rama `ros2` y aplica `ros2/third_party/lio_sam_jazzy.patch` (C++17, Eigen3, `shared_ptr` de GTSAM 4.2+ y un
prior más firme en el primer keyframe, sin el cual GTSAM 4.3 lanzaba `IndeterminateSystemException`).
`slam:=both` corre los dos.

Las paredes rugosas no son solo estética: con paredes planas el LiDAR no tiene nada que fije la posición a lo
largo de la galería y tanto LIO-SAM como KISS-ICP "patinaban" (degeneración típica de túneles con shotcrete liso).

En la mina el mapa se arma con la pose que estimó el robot, como pasaría bajo tierra, y las consultas se graban
con la pose verdadera del simulador, que solo sirve para evaluar.

## Uso

```bash
source ~/vpr_ws/env.sh                          # lo crea ros2/setup_ws.sh

# ver un mundo (con ventana de Gazebo) y mover el robot con el teclado
ros2 launch anyloc_sim sim.launch.py world:=campus_night
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/panther/cmd_vel
ros2 run rqt_image_view rqt_image_view /zed/zed_node/left/image_rect_color

# todo el flujo: grabar, mapa, evaluación offline y localización en vivo
bash ros2/demo_sim.sh campus
bash ros2/demo_sim.sh mine                      # SLAM=lio_sam si está compilado
```

`demo_sim.sh` usa el grabador y el nodo de `vpr_ros`, igual que en el robot, y deja todo en `~/vpr_sim/`:
las rutas (`campus_sim/`, `mine_sim_dark/`, ...), el mapa (`maps/`), la evaluación offline de cada método
(`results/offline_*.jsonl`) y el error de cada localización en vivo (`results/live_eval_*.csv`).

## Limitaciones

- Texturas, iluminación y polvo son mucho más simples que en un campus o una mina reales. Los
  resultados sirven para validar el flujo y comparar condiciones entre sí, no reemplazan al dataset real.
- Las cámaras simuladas no tienen exposición automática, ruido ni desenfoque por movimiento.
- Las partículas de polvo no reciben luz (se ven igual con y sin luminarias) y son siempre visibles,
  como polvo iluminado por los focos del robot.
- Sin GPU, Gazebo renderiza por software y la simulación corre más lenta que el tiempo real. El
  grabador y el nodo usan el tiempo simulado, así que los datos no cambian.
