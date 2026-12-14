# ROS 2: grabar rutas, armar el mapa y localizar con el Panther

Hay dos paquetes. `vpr_ros` es el que va en el robot. `anyloc_sim` es el Panther con la ZED X en Gazebo y sirve
para probar todo sin el robot.

| Pieza | Qué hace |
|---|---|
| `vpr_ros/map_recorder` | Se suscribe a la imagen y a la posición (GNSS u odometría) y guarda un cuadro cada 2 m en el formato de ruta (`db/`, `query/`, `*_poses.csv`) |
| `vpr_ros/build_map` | Procesa la base de una ruta con todos los métodos (AnyLoc, CLS, VLAD-SIFT, BoVW) y los puntos SIFT y XFeat, y lo guarda en un `.pt` |
| `vpr_ros/place_recognition` | Carga el mapa, ubica la última imagen (servicio `~/localize` o cada `1/rate_hz` s), verifica los 10 primeros candidatos y publica el resultado |
| `anyloc_sim` | Mundos de campus y mina, Panther con ZED X, seguidor de ruta y `live_eval`, que mide el error en vivo |
| `demo_sim.sh` | Todo el flujo en simulación, de la grabación a la localización en vivo |
| `setup_ws.sh` | Workspace, entorno de Python y compilación |

El nodo de localización llama a `vpr/localizer.py`, que usa las mismas funciones que los experimentos. Por eso
`python -m vpr.localizer eval` sobre una ruta da los mismos números que el nodo.

## Seguridad en el Panther

- `place_recognition` se suscribe solo a la imagen de la cámara y publica solo en `/place_recognition/*`.
  `map_recorder` solo se suscribe. Ninguno publica movimiento ni toca los tópicos del Panther, así que
  `/panther/cmd_vel` sigue siendo la única salida de movimiento y el flujo de suscripciones no cambia.
- El único nodo que mueve un robot es el seguidor de ruta de la simulación. Publica en `/panther/cmd_vel` solo
  después de recibir `/sim/ground_truth`, que no existe en el robot, y la simulación corre con
  `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`.

## Tópicos y parámetros de `place_recognition`

| Tópico | Tipo | Contenido |
|---|---|---|
| `~/result` | `std_msgs/String` | JSON con `best` (imagen, x, y, similitud, inliers), los `candidates`, `accepted` y los tiempos `ms` |
| `~/position` | `geometry_msgs/PointStamped` | posición del lugar reconocido, solo si tiene al menos `min_inliers` inliers |
| `~/debug_image` | `sensor_msgs/Image` | consulta, candidatos y líneas de inliers (solo si alguien está suscrito) |
| `~/localize` | `std_srvs/Trigger` | servicio: ubica la última imagen y responde el JSON |

Los parámetros están comentados en `vpr_ros/config/place_recognition.yaml`. Los principales son `method`
(anyloc, cls, vlad-sift o bovw), `verifier` (none, sift-semejanza, sift-fundamental o xfeat-fundamental),
`image_topic` y `rate_hz`. Todos se cambian al lanzar, por ejemplo `method:=cls`.

## PC del AMTC: simulación

Con ROS 2 Jazzy en `/opt/ros/jazzy`, el script lo usa y no corre sudo: si falta un paquete, imprime la línea
de `apt` para instalarlo y se detiene. Sin `/opt/ros/jazzy`, `CONDA=1 bash ros2/setup_ws.sh` instala ROS 2 y
Gazebo Harmonic desde RoboStack dentro de `~/vpr_ws/.conda` (unos 8 GB, sin sudo). Esa variante es la que se
probó completa, con `demo_sim.sh campus` de principio a fin.

```bash
cd ~/anyloc-desde-cero
bash ros2/setup_ws.sh                  # ~/vpr_ws, entorno ~/vpr_ws/.venv con torch y numpy < 2
tmux new -d -s sim "bash -c 'source ~/vpr_ws/env.sh && cd ~/anyloc-desde-cero && bash ros2/demo_sim.sh campus 2>&1 | tee ~/demo_campus.log'"
tail -f ~/demo_campus.log              # Ctrl+C solo deja de mirar; la demo sigue en tmux
```

La demo graba el campus de día (mapa, con GNSS) y de noche (consultas, desplazadas 1 m), arma el mapa, evalúa
ocho combinaciones de método y verificación y termina con el robot recorriendo la noche mientras el nodo localiza.

Si la GPU de 6 GB no alcanza para Gazebo y ViT-g a la vez, se puede armar el mapa con imágenes más chicas,
`MAP_SET="resize=420x672" bash ros2/demo_sim.sh campus` (borrando antes `~/vpr_sim/maps/campus.pt`).

## Jetson del Panther

La Jetson es una AGX Orin con L4T R39.2 (línea JetPack 7), Ubuntu 24.04 y CUDA 13.2, así que le corresponde
ROS 2 Jazzy, igual que el PC del AMTC.

1. **Código y pesos.** Desde el PC del AMTC se copian el repo y los pesos de DINOv2 (ViT-g pesa ~4.2 GiB) para
   no bajarlos de nuevo. `<USUARIO_JETSON>` e `<IP_JETSON>` son el usuario y la IP de la Jetson en la red del laboratorio.

   ```bash
   rsync -av --exclude data --exclude cache --exclude results ~/anyloc-desde-cero <USUARIO_JETSON>@<IP_JETSON>:~/
   ```
   ```bash
   rsync -av --mkpath ~/.cache/torch/hub/checkpoints/dinov2_vitg14_pretrain.pth <USUARIO_JETSON>@<IP_JETSON>:~/.cache/torch/hub/checkpoints/
   ```

2. **Entorno.** `SIM=0` deja fuera Gazebo. `TORCH_INDEX` es el índice de pip con el que torch vio la GPU de
   la Orin en la prueba previa.

   ```bash
   cd ~/anyloc-desde-cero
   SIM=0 TORCH_INDEX=https://download.pytorch.org/whl/cu130 bash ros2/setup_ws.sh
   source ~/vpr_ws/env.sh
   ```

3. **Tópico de la ZED.** El nombre depende de la versión del wrapper, así que se revisa en el robot:

   ```bash
   ros2 topic list | grep -i -E 'zed.*(image|rect)'
   ros2 topic echo --once --field encoding /zed/zed_node/left/image_rect_color
   ```

## Con el robot: grabar, armar el mapa y localizar

Dos recorridos por la misma ruta. El primero es el mapa y el segundo da las consultas para evaluar.
Con GNSS RTK las posiciones de los dos quedan en el mismo marco gracias al `origin.json` que deja el primero.

```bash
# recorrido 1 (mapa), con el robot manejado como siempre
ros2 launch vpr_ros map_recorder.launch.py out_dir:=~/rutas/campus split:=db image_topic:=<tópico de la ZED>
# recorrido 2 (consultas)
ros2 launch vpr_ros map_recorder.launch.py out_dir:=~/rutas/campus split:=query image_topic:=<tópico de la ZED>

# mapa (en la Jetson o en el PC del AMTC, copiando después el .pt y la carpeta de la ruta)
python -m vpr.localizer build --route ~/rutas/campus --out ~/mapas/campus.pt --set resize=600x960
# evaluación offline de cada método con las consultas del recorrido 2
python -m vpr.localizer eval --map ~/mapas/campus.pt --route ~/rutas/campus --method anyloc --verifier xfeat-fundamental

# localización en vivo
ros2 launch vpr_ros place_recognition.launch.py map_file:=~/mapas/campus.pt image_topic:=<tópico de la ZED>
ros2 service call /place_recognition/localize std_srvs/srv/Trigger
ros2 run rqt_image_view rqt_image_view /place_recognition/debug_image
```

`resize=600x960` deja la imagen de la ZED X (1920x1200 en HD1200) en el tamaño de la cámara simulada. Con la
resolución completa ViT-g procesaría ~11 600 parches por imagen en vez de ~2 900. Si la posición viene de la
odometría y no del GNSS, se agrega `pose_topic:=<tópico> pose_type:=odom` al grabador, y los dos recorridos
tienen que partir del mismo punto.
