# Procedencia de las mallas

Las mallas de esta carpeta se copiaron sin modificar de repositorios con licencia Apache-2.0.
El modelo SDF que las usa (`anyloc_sim/make_panther.py`) es propio del proyecto.

| Archivo | Origen | Commit |
|---|---|---|
| `meshes/base.dae` | [husarion/husarion_ugv_ros](https://github.com/husarion/husarion_ugv_ros), `husarion_ugv_description/meshes/panther/base.dae` | 559e784 |
| `meshes/{fl,fr,rl,rr}_wheel.dae` | ídem, `husarion_ugv_description/meshes/WH01/` (ruedas estándar del Panther) | 559e784 |
| `meshes/zedx.stl` | [stereolabs/zed-ros2-description](https://github.com/stereolabs/zed-ros2-description), `meshes/zedx.stl` | 2246824 |
| `meshes/ouster_os01.dae` | [husarion/husarion_components_description](https://github.com/husarion/husarion_components_description), `meshes/ouster_os01.dae` | b88bb1c |

Dimensiones, masas e inercias del Panther (radio de rueda 0,1825 m, distancia entre ejes 0,44 m,
separación de ruedas 0,697 m, 43 kg) se tomaron de `panther_macro.urdf.xacro`, `base.urdf.xacro` y
`config/WH01.yaml` del mismo repositorio de Husarion. La base estéreo de la ZED X (12 cm) sale de
`zed_macro.urdf.xacro` de Stereolabs.
