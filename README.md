# AnyLoc desde cero

Reimplementación de AnyLoc-VLAD-DINOv2 (Keetha et al., *AnyLoc: Towards Universal Visual Place Recognition*, RA-L 2024) para el proyecto R3 de EL7008. Incluye baselines clásicos, un re-ranking por verificación geométrica y nodos de ROS 2 para la ZED X del Husarion Panther. La tabla de procedencia dice qué código es nuevo, cuál es modificado y cuál se usa del original.

## Estructura

| Carpeta | Contenido |
|---|---|
| `vpr/` | Todo el método. La Parte 1 se lee en el orden `data`, `backbone`, `kmeans`, `vlad`, `retrieval`, `config` y `run`. La Parte 2 está en `local`, `bovw`, `baselines`, `rerank` (la extensión), `viz`, `localizer` y `demo` |
| `configs/` | Un YAML por experimento del informe |
| `scripts/` | Instalación (`setup_env.sh`), descarga de datos (`descargar_datos.sh`), grabación de recorridos con la ZED X (`grabar_zed.py`) y armado de la ruta propia (`armar_ruta.py`) |
| `ros2/vpr_ros/` | Paquete de ROS 2 con el grabador de rutas y el nodo de reconocimiento de lugares (ver `ros2/README.md`) |
| `docs/demo.md` | Comandos de la demo en vivo |

Cada archivo empieza con un docstring que explica qué hace y por qué.

## Procedencia

| Parte | Tipo | Origen |
|---|---|---|
| `vpr/`, `scripts/` y `configs/` | Nuevo | Escrito para este proyecto, salvo las dos funciones de `vpr/rerank.py` de la fila siguiente |
| `ransac_similarity` y `match_ratio` en `vpr/rerank.py` | Modificado | Tarea 2 de EL7008 (genTransform, computeConsensus, filterMatches), vectorizado con el mismo resultado |
| Protocolo de evaluación en `vpr/data.py` (splits, radio de 10 m, tamaños) | Nuevo, con los valores del original | Código y paper de AnyLoc |
| `ros2/vpr_ros/` | Nuevo | Escrito para este proyecto |
| DINOv2, código y pesos | Original, sin cambios | Meta, vía `torch.hub` en el commit `7764ea0f` (Apache 2.0) |
| XFeat, código y pesos | Original, sin cambios | Potje et al. (verlab), clon en el commit `e92685f5` (Apache 2.0) |

## Instalación

```bash
git clone https://github.com/eldiddy/el7008_proyecto_anyloc anyloc-desde-cero
cd anyloc-desde-cero
bash scripts/setup_env.sh          # venv en ~/venvs/anyloc, dependencias, DINOv2 y XFeat en commits fijos
source ~/venvs/anyloc/bin/activate
```

Los pesos de DINOv2 se descargan la primera vez que se usa cada modelo (el archivo de ViT-g/14 pesa ~4.2 GiB).

## Datos

```bash
bash scripts/descargar_datos.sh    # Gardens y Baidu en data/, con una revisión de conteos al final
```

17 Places se baja a mano desde el Box de AnyLoc y su carpeta con `ref/` se deja en `data/17places/`. Solo hace falta para el vocabulario por dominio.

| Dataset | Carpeta | Uso | Fuente |
|---|---|---|---|
| Gardens Point Walking | `data/gardens/` | 200 imágenes de día como base y 200 de noche como consultas | [Zenodo 4590133](https://zenodo.org/records/4590133), `GardensPointWalking.zip` (32 MB, CC BY 4.0) |
| Baidu Mall | `data/baidu/` | 689 imágenes de base y 2292 consultas, positivos a 10 m | Dropbox de los autores enlazado en el README de AnyLoc, `IDL_dataset_cvpr17_3852.zip` (~4 GB) |
| 17 Places | `data/17places/` | Solo el vocabulario por dominio (406 imágenes de referencia) | Carpeta pública de Box enlazada en el README de [AnyLoc/Revisit-Anything](https://github.com/AnyLoc/Revisit-Anything), `17places_only_dataset.zip` (61 MB) |

## Reproducir el informe

Todos los resultados del informe se corrieron en un PC con una RTX 2060 de 6 GB. Cada corrida agrega a `results/resultados.csv` una fila por configuración, con todos sus parámetros, el commit, el tiempo por imagen y la memoria de GPU. Vocabularios y descriptores quedan en `cache/` y no se recalculan.

Salvo la fila de vocabulario por dominio de la Tabla I, el informe usa el vocabulario de cada mapa. Si existe `data/17places/`, las configs arman el vocabulario por dominio, así que se agrega `--set vocab.mode=map` como en la tabla.

| Experimento | Comando | En el informe |
|---|---|---|
| E1, reproducción | `python -m vpr.run configs/e1_reproduccion.yaml --set vocab.mode=map` | Tabla I |
| E1, vocabulario por dominio | `python -m vpr.run configs/e1_vocab_dominio.yaml` | Tabla I |
| E2, baselines (CPU) | `python -m vpr.baselines configs/e2_baselines.yaml` | Tabla II |
| E3, configuraciones para el Panther | `python -m vpr.run configs/e3_panther.yaml --set vocab.mode=map` | Tabla II |
| E4, re-ranking (después de E2 y E3) | `python -m vpr.rerank configs/e4_rerank.yaml` | Tablas II y III, Figs. 3 y 7 |
| E5, bloque de la red | `python -m vpr.run configs/e5_capas.yaml --set vocab.mode=map` | Fig. 4a |
| E6, tamaño del vocabulario | `python -m vpr.run configs/e6_vocabulario.yaml --set vocab.mode=map` | Fig. 4b |
| E7, faceta | `python -m vpr.run configs/e7_facetas.yaml --set vocab.mode=map` | Sección «Capa de DINOv2 y tamaño del vocabulario» |
| E8, ruta propia | `python -m vpr.run configs/e8_campus.yaml`, y E2 y E4 con `--set datasets=[campus]` | Tabla II y sección «Ruta propia del campus» |
| E9, resolución | `python -m vpr.run configs/e9_resolucion.yaml --set vocab.mode=map` | Tabla V |
| E10, tamaño del modelo | `python -m vpr.run configs/e10_modelos.yaml --set vocab.mode=map` | Tabla V |
| E11, raíz con signo | `python -m vpr.run configs/e11_power_norm.yaml --set vocab.mode=map` | Tabla V |

La ruta propia se arma con `scripts/armar_ruta.py` a partir de los dos recorridos grabados con `scripts/grabar_zed.py`. `configs/prueba_cpu.yaml` es una prueba rápida en CPU con ViT-S que no aparece en el informe.

## Diferencias con la implementación original

- **VLAD vectorizado.** El original arma VLAD imagen por imagen con un tensor de P x K x D. Aquí la suma de residuos de un centro se calcula como (suma de sus parches) − n·centro, para un lote completo.
- **k-means propio.** En vez de `fast_pytorch_kmeans`, un k-means esférico con k-means++, 3 reinicios, semilla fija y lectura por bloques cuando los parches no caben en la GPU.
- **Red recortada.** Solo se ejecutan los bloques hasta el último que se necesita, y todas las capas y facetas salen de una pasada.
- **Ground truth de Gardens.** Se calcula como ±2 cuadros sobre las secuencias alineadas, en vez de leer el `.npy` de los autores.
- **Caché y CSV.** Cada experimento deja una fila por configuración y no recalcula lo que ya existe.

## ROS 2 y demo

`ros2/README.md` explica cómo compilar `vpr_ros`, armar el mapa de una ruta y lanzar el nodo, que solo lee la imagen de la ZED y publica en `/place_recognition/*`. `docs/demo.md` tiene los comandos de la demo en vivo, con la captura en la Jetson del Panther y el cálculo en un computador de la red.
