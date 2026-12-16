# ROS 2: paquete vpr_ros

`vpr_ros` aplica a la imagen de la ZED X el mismo localizador de `vpr/localizer.py`, que usa las mismas funciones que los experimentos. Por eso `python -m vpr.localizer eval` sobre una ruta da los mismos números que el nodo.

| Nodo | Qué hace |
|---|---|
| `map_recorder` | Se suscribe a la imagen y a la posición y guarda un cuadro cada 2 m en el formato de ruta que lee `vpr/data.py` (`db/`, `query/`, `*_poses.csv`) |
| `build_map` | Procesa la base de una ruta con todos los métodos (AnyLoc, CLS, VLAD-SIFT, BoVW) y los puntos SIFT y XFeat, y lo guarda en un `.pt`. Es lo mismo que `python -m vpr.localizer build` |
| `place_recognition` | Carga el mapa, ubica la última imagen (servicio `~/localize` o cada `1/rate_hz` s), verifica los 10 primeros candidatos y publica el resultado |

`place_recognition` se suscribe solo a la imagen de la cámara y publica solo en `/place_recognition/*`, y `map_recorder` solo se suscribe. Ninguno publica movimiento ni toca los tópicos del Panther.

## Tópicos de `place_recognition`

| Tópico | Tipo | Contenido |
|---|---|---|
| `~/result` | `std_msgs/String` | JSON con `best` (imagen, x, y, similitud, inliers), los `candidates`, `accepted` y los tiempos `ms` |
| `~/position` | `geometry_msgs/PointStamped` | posición del lugar reconocido, solo si tiene al menos `min_inliers` inliers |
| `~/debug_image` | `sensor_msgs/Image` | consulta, candidatos y líneas de inliers (solo si alguien está suscrito) |
| `~/localize` | `std_srvs/Trigger` | servicio que ubica la última imagen y responde el JSON |

Los parámetros están comentados en `vpr_ros/config/place_recognition.yaml`. Los principales son `method` (anyloc, cls, vlad-sift o bovw), `verifier` (none, sift-semejanza, sift-fundamental o xfeat-fundamental), `image_topic` y `rate_hz`, y todos se cambian al lanzar, por ejemplo `method:=cls`.

## Instalación

```bash
cd ~/anyloc-desde-cero
bash ros2/setup_ws.sh            # con ROS 2 Jazzy en /opt/ros/jazzy (sin ROS instalado: CONDA=1 bash ros2/setup_ws.sh)
source ~/vpr_ws/env.sh           # en cada terminal
```

El script arma `~/vpr_ws` con un enlace al paquete, un entorno de Python con torch y numpy < 2 (los mensajes de Jazzy están compilados con numpy 1.x) y compila con colcon. Si falta un paquete de apt, imprime la línea para instalarlo y se detiene. `TORCH_INDEX` elige el índice de pip de torch, por ejemplo `https://download.pytorch.org/whl/cu126`.

## Uso

Se graban dos recorridos por la misma ruta. El primero es el mapa y el segundo da las consultas para evaluar.

```bash
# recorrido 1 (mapa) y recorrido 2 (consultas)
ros2 launch vpr_ros map_recorder.launch.py out_dir:=~/rutas/campus split:=db image_topic:=<tópico de la ZED>
ros2 launch vpr_ros map_recorder.launch.py out_dir:=~/rutas/campus split:=query image_topic:=<tópico de la ZED>

# mapa y evaluación offline con las consultas del recorrido 2
python -m vpr.localizer build --route ~/rutas/campus --out ~/mapas/campus.pt --set resize=600x960
python -m vpr.localizer eval --map ~/mapas/campus.pt --route ~/rutas/campus --method anyloc --verifier xfeat-fundamental

# localización en vivo
ros2 launch vpr_ros place_recognition.launch.py map_file:=~/mapas/campus.pt image_topic:=<tópico de la ZED>
ros2 service call /place_recognition/localize std_srvs/srv/Trigger
ros2 run rqt_image_view rqt_image_view /place_recognition/debug_image
```

`resize=600x960` reduce la imagen de la ZED X (1920x1200). A resolución completa ViT-g procesaría unos 11 600 parches por imagen en vez de unos 2 900. La posición se lee de `pose_topic`, como `NavSatFix` (`pose_type:=fix`) o `Odometry` (`pose_type:=odom`). Con odometría, los dos recorridos tienen que partir del mismo punto.
