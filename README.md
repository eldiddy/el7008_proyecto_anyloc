# AnyLoc desde cero

Reimplementación del pipeline AnyLoc-VLAD-DINOv2 (Keetha et al., *AnyLoc: Towards Universal Visual Place Recognition*, RA-L 2024) para el proyecto R3 de EL7008. Todo el código de `vpr/` se escribió para este proyecto. El repositorio oficial de AnyLoc solo aparece dentro de un test, como referencia numérica para comprobar que nuestro VLAD entrega lo mismo.

## Cómo funciona

```
imagen ─► DINOv2 hasta el bloque L ─► faceta (p. ej. value) de cada parche, P x D
                                         │
 bases de los mapas a 320x320 ───────────┼─► k-means esférico ─► K centros (vocabulario)
                                         │
                                         └─► VLAD con los K centros ─► descriptor de K·D
consulta ─► descriptor ─► similitud coseno contra la base ─► N mejores ─► Recall@N
```

1. DINOv2 entrega una característica por cada parche de 14x14 px. No se usa la salida final de la red sino una "faceta" de un bloque intermedio (la proyección value del bloque 31 en ViT-g/14, según el paper).
2. Con las imágenes de la base se arma un vocabulario de K centros mediante k-means sobre la esfera (similitud coseno).
3. VLAD resume los P parches de una imagen en un solo vector: suma, para cada centro, los residuos de los parches que caen en él.
4. Cada consulta se compara con toda la base por similitud coseno. Recall@N es el porcentaje de consultas con al menos un acierto entre las N primeras.

## Orden de lectura

| Archivo | Qué hace |
|---|---|
| `vpr/data.py` | Datasets, ground truth y preprocesamiento (tamaño, recorte a múltiplos de 14, normalización) |
| `vpr/backbone.py` | DINOv2 recortado hasta el último bloque necesario y extracción de facetas |
| `vpr/kmeans.py` | k-means esférico con k-means++, reinicios y datos por bloques |
| `vpr/vlad.py` | VLAD vectorizado para un lote, GeM |
| `vpr/retrieval.py` | Búsqueda exhaustiva y Recall@N |
| `vpr/config.py` | Configuración YAML y barridos |
| `vpr/run.py` | Experimento completo con caché y salida a CSV |
| `vpr/bench.py`, `vpr/report.py` | Prueba de tiempo y memoria, tablas de resultados |
| `vpr/unzip.py` | Descompresión de zips de más de 4 GiB escritos sin ZIP64 (lo usa `descargar_datos.sh`) |

Parte 2 (baselines clásicos y re-ranking), en este orden:

| Archivo | Qué hace |
|---|---|
| `vpr/local.py` | SIFT, RootSIFT y XFeat, con caché por dataset |
| `vpr/bovw.py` | BoVW con tf-idf y VLAD sobre RootSIFT (reutiliza `kmeans.py` y `vlad.py`) |
| `vpr/baselines.py` | Experimento E2, mismas columnas de CSV que `run.py` |
| `vpr/rerank.py` | Calces, RANSAC por semejanza de la Tarea 2, matriz fundamental y reordenamiento del top-10 (E4) |
| `vpr/viz.py` | Figuras de candidatos antes y después, y líneas de inliers |
| `vpr/localizer.py` | Mapa de una ruta y localización de una imagen en memoria (lo que usa el nodo de ROS 2) |
| `vpr/demo.py` | Demo en el notebook: pide la imagen a la Jetson (o la toma de un recorrido grabado) y la muestra ubicada en el mapa |
| `scripts/grabar_zed.py`, `scripts/armar_ruta.py` | Grabación de recorridos y captura para la demo con la ZED en `zed_dev`, y alineación de dos recorridos |
| `ros2/vpr_ros/` | Paquete de ROS 2: grabador de rutas, nodo de localización y `build_map` (ver `ros2/README.md`) |
| `ros2/anyloc_sim/` | Gazebo con el Panther y la ZED X, para probar todo sin el robot |

Los tests siguen el mismo orden (`tests/test_data.py`, `test_backbone.py`, ...). Los de la parte 2 están en `tests/test_parte2.py`, `test_localizer.py`, `test_demo.py` y `test_ros_nodes.py` (este último prueba los nodos con un ROS simulado en `tests/ros_stubs.py`).

## Instalación

```bash
git clone https://github.com/eldiddy/el7008_proyecto_anyloc anyloc-desde-cero   # las guías usan ~/anyloc-desde-cero
cd anyloc-desde-cero
bash scripts/setup_env.sh          # venv en ~/venvs/anyloc, dependencias, DINOv2 y XFeat en commits fijados
source ~/venvs/anyloc/bin/activate
python -m pytest -q tests          # 99 tests en CPU, sin descargar pesos (2 se omiten si no se define ANYLOC_REPO)
```

Si la terminal tiene ROS cargado (`source /opt/ros/jazzy/setup.bash` en el `.bashrc`), pytest intenta cargar los plugins de ROS y falla con `No module named 'lark'`. En ese caso se corre `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests`.

El entorno no toca el Python del sistema. Los pesos de DINOv2 se descargan la primera vez que se usa cada modelo y quedan en `~/.cache/torch/hub` (ViT-g/14 tiene ~1100 millones de parámetros y su archivo pesa ~4.2 GiB).

## Datos

```bash
bash scripts/descargar_datos.sh    # Gardens y Baidu en data/, y una revisión de conteos
python -m vpr.data data            # repite la revisión cuando se quiera
```

| Dataset | Uso | Fuente | Tamaño |
|---|---|---|---|
| Gardens Point Walking | evaluación (200 base día derecha, 200 consultas noche derecha) | Zenodo 4590133, `GardensPointWalking.zip`, CC BY 4.0 | 32 MB |
| Baidu Mall | evaluación (689 base, 2292 consultas, positivos a 10 m) | Dropbox de los autores, enlace del README de AnyLoc | ~4 GB |
| 17 Places | solo vocabulario (406 imágenes de referencia) | Box del grupo de AnyLoc, `17places_only_dataset.zip`, ver abajo | 61 MB |

`scripts/descargar_datos.sh` no baja 17 Places. La carpeta `Datasets-All` del SharePoint de AnyLoc está vacía, pero el grupo de AnyLoc enlaza en el README de [AnyLoc/Revisit-Anything](https://github.com/AnyLoc/Revisit-Anything) una carpeta pública de Box (`eccv-2024`) con `17places_only_dataset.zip`. A mano basta bajarlo con `wget` desde ese Box, descomprimirlo y mover a `data/17places/` la carpeta que contiene `ref/`. `notebooks/colab_vocab_dominio.ipynb` hace lo mismo de forma automática.

Si falta 17 Places, los experimentos usan el vocabulario de cada mapa (solo su base) en vez del vocabulario interior común, avisan en el log y lo anotan en la columna `vocabulario` del CSV.

## Experimentos

| Exp. | Config | Qué cambia |
|---|---|---|
| E1 | `configs/e1_reproduccion.yaml` | Reproducción con el protocolo oficial (ViT-g/14, bloque 31, value, K=32), con GeM y CLS en la misma pasada |
| E1 | `configs/e1_vocab_dominio.yaml` | VLAD de E1 con vocabulario por dominio (Baidu, Gardens y 17 Places) y por mapa. Necesita `data/17places/` |
| E2 | `configs/e2_baselines.yaml` | Baselines BoVW-SIFT (1024 palabras) y VLAD-SIFT (K=64), en CPU |
| E3 | `configs/e3_panther.yaml` | Configuraciones de DINOv2 candidatas para el Panther (bloques 31 y 35, K=32 y 128, más CLS), guardando su top-10 |
| E4 | `configs/e4_rerank.yaml` | Re-ranking del top-10 con tres verificaciones (SIFT y semejanza, SIFT y fundamental, XFeat y fundamental) |
| E5 | `configs/e5_capas.yaml` | Bloque de la red (7 bloques entre 11 y 39) |
| E6 | `configs/e6_vocabulario.yaml` | K = 8, 16, 32, 64, 128 |
| E7 | `configs/e7_facetas.yaml` | Faceta: query, key, value, token |
| E8 | `configs/e8_campus.yaml` | Ruta propia del campus: bloques 27, 31 y 35, K = 32, 64 y 128, VLAD y CLS a 600x960 (E2 y E4 se corren sobre ella con `--set datasets=[campus]`) |
| E9 | `configs/e9_resolucion.yaml` | Resolución de evaluación (oficial, 320x320, lado menor 320 y 480) |
| E10 | `configs/e10_modelos.yaml` | ViT-S, B, L y g |
| E11 | `configs/e11_power_norm.yaml` | Normalización por potencia (raíz con signo) antes de la intra-normalización |
| | `configs/prueba_cpu.yaml` | Prueba de humo en CPU con ViT-S, solo Gardens |

Para correr:

```bash
python -m vpr.bench configs/e1_reproduccion.yaml        # 1-2 min: tiempo y memoria reales en la GPU
bash scripts/lanzar.sh configs/e1_reproduccion.yaml     # en tmux, log en logs/
bash scripts/lanzar.sh configs/e5_capas.yaml configs/e6_vocabulario.yaml configs/e7_facetas.yaml
python -m vpr.report results/resultados.csv --rerank results/rerank.csv > results/tablas.md
```

En el informe, E1 y E5 a E7 usan el vocabulario por mapa. Con `data/17places/` presente esas configs arman el vocabulario por dominio, así que para repetirlas se agrega `--set vocab.mode=map` (`e1_vocab_dominio.yaml` no cambia con ese valor, porque su barrido prueba los dos vocabularios). Todos los resultados del informe se corrieron en un mismo PC con una RTX 2060 de 6 GB:

```bash
bash scripts/lanzar.sh configs/e1_reproduccion.yaml configs/e5_capas.yaml configs/e6_vocabulario.yaml \
    configs/e7_facetas.yaml configs/e1_vocab_dominio.yaml --set vocab.mode=map
```

La parte 2 corre en este orden, porque E4 lee los rankings que dejan E2 y E3 en `results/rankings/`. `lanzar.sh` elige el módulo por el nombre de la config (`vpr.baselines` para E2, `vpr.rerank` para E4):

```bash
bash scripts/lanzar.sh configs/e3_panther.yaml          # GPU
bash scripts/lanzar.sh configs/e2_baselines.yaml        # CPU, puede ir en paralelo con E3
bash scripts/lanzar.sh configs/e4_rerank.yaml           # cuando terminen los dos; deja results/rerank.csv y results/figuras_rerank/
```

Para dejarla corriendo sin nadie al frente está `scripts/parte2.sh`. Encadena en una sesión de tmux la descarga de datos, los tests, el bench, E3 y E2 a la vez, E4, las tablas y, si ya se corrió `ros2/setup_ws.sh`, la demo de Gazebo. Al final deja `~/parte2_resultados.tar.gz` con `results/` y `logs/`. Si un paso falla, se anota y se sigue con el siguiente. Para que tmux siga vivo al cerrar la sesión gráfica hay que activar una vez `loginctl enable-linger`.

```bash
loginctl enable-linger                 # una vez; con eso los procesos del usuario siguen después de cerrar sesión
bash scripts/parte2.sh                 # vuelve de inmediato; la cadena corre en la sesión tmux 'parte2'
cat logs/parte2_estado.txt             # una línea por paso con su código de salida
```

`lanzar.sh` corre las configuraciones en serie porque ViT-g usa casi toda una GPU de 6 GB. Cualquier valor se cambia sin editar el YAML con `--set`, por ejemplo `--set batch_size=2` o `--set eval_resize.baidu=320x320`.

Los centros y descriptores se guardan en `cache/` con un nombre que depende de toda la configuración que los produjo. Repetir o extender un experimento reutiliza lo que ya existe (E5 a E7 reutilizan el vocabulario y los descriptores de E1 en la fila que coincide). Borrar `cache/` obliga a recalcular todo.

### En Colab

Los notebooks sirven para correr sin una GPU propia. `notebooks/colab_reproduccion_barridos.ipynb` corre E1 y E5 a E7 en la GPU de Colab. Lee el código (`anyloc-desde-cero.tar.gz`) y los zips de datos desde `MyDrive/EL7008_AnyLoc/`, y deja vocabularios, CSV, logs y un `estado.txt` con el avance en `MyDrive/EL7008_AnyLoc/desde_cero/salida/`. Como Colab gratis tiene 12.7 GB de RAM, arma el vocabulario de a 2 facetas por pasada (`--set vocab.facets_per_pass=2`), lo que da los mismos centros que todas juntas (`tests/test_pipeline.py`). Si la sesión se corta, volver a ejecutar todo salta los experimentos terminados.

`notebooks/colab_vocab_dominio.ipynb` corre `configs/e1_vocab_dominio.yaml` (VLAD de E1 con vocabulario por dominio, que incluye 17 Places, y con vocabulario por mapa) en la GPU de Colab. Clona este repositorio y baja los datos solo: Gardens de Zenodo, Baidu del Dropbox de sus autores y `17places_only_dataset.zip` (61 MB) de la carpeta pública de Box que el grupo de AnyLoc enlaza en el README de [AnyLoc/Revisit-Anything](https://github.com/AnyLoc/Revisit-Anything). Con `MONTAR_DRIVE = True` toma los zips de `MyDrive/EL7008_AnyLoc/datasets/` y guarda los resultados en `MyDrive/EL7008_AnyLoc/vocab_dominio/`.

### Rutas propias

Además de Gardens y Baidu, `load_dataset` acepta una ruta grabada con el robot o en simulación. Basta una carpeta `data/<nombre>/` con `db/`, `query/`, `db_poses.csv` y `query_poses.csv` (columnas `filename,x,y`, en metros). Una consulta tiene como positivos las imágenes de la base a menos de 5 m. Es el mismo formato que deja el grabador del paquete de ROS 2, así que cualquier config sirve con `--set datasets=[<nombre>]`.

La ruta del campus se grabó dos veces con la ZED X del Panther usando `scripts/grabar_zed.py`, que corre en la Jetson dentro del contenedor `zed_dev` (solo necesita pyzed y numpy) y guarda una imagen cada 2 m con la posición de la odometría visual-inercial de la cámara. Cada recorrido tiene su propio origen, así que `scripts/armar_ruta.py` junta los dos y lleva las posiciones del segundo al marco del primero con una rotación y traslación en el plano ajustadas por ICP entre las trayectorias (solo posiciones, nunca imágenes). En la ruta grabada el 4 y el 7 de diciembre el giro fue de 5.5°. Sin corregirlo, 62 de las 241 consultas quedaban sin ninguna imagen de la base a 5 m, y después de alinear la distancia al vecino más cercano es de 0.55 m en mediana y 1.9 m como máximo. Las posiciones originales quedan en `query_poses_zed.csv` y el ajuste en `alineacion.json`. `configs/e8_campus.yaml` evalúa AnyLoc y CLS en esa ruta.

## Re-ranking (parte 2)

El descriptor global ordena la base por parecido general y la verificación geométrica revisa los 10 primeros candidatos. Para cada par se buscan calces entre puntos locales, se ajusta con RANSAC una transformación y se reordena por número de inliers (los empates se deciden por la similitud global). Hay dos modelos.

- **Semejanza (Tarea 2).** Escala, rotación y traslación a partir de un solo calce SIFT, con la prueba de razón 0.75 y 100 intentos de la tarea. Está vectorizado, pero da lo mismo que los loops originales. Solo funciona con SIFT, porque necesita la escala y la orientación de cada punto.
- **Matriz fundamental.** MAGSAC++ de OpenCV con umbral de 3 px. No supone una escena plana, así que es el modelo que corresponde a dos fotos de un lugar tomadas desde posiciones distintas. Se usa con SIFT y con XFeat (Potje et al., CVPR 2024).

`results/rerank.csv` trae, por dataset, ranking, verificación y umbral, el Recall antes y después, la mediana de inliers del primer candidato del descriptor global y el tiempo por consulta en un núcleo.

El umbral `min_inliers` (en la config de E4, `[0, 15]`) hace que un candidato con menos inliers cuente como 0, así que si ningún candidato lo alcanza queda el orden del descriptor global. Hace falta porque en Gardens, de día contra noche, SIFT casi no calza (el lugar correcto tiene ~3 inliers) y reordenar por ese ruido baja el R@1 de AnyLoc de 98 a 78. Además la matriz fundamental se ajusta con 7 u 8 calces cualesquiera, así que con pocos calces siempre da ~8 inliers. El nodo tiene el mismo umbral en `rerank_min_inliers` y `vpr.localizer eval` en `--min-inliers`.

## Demo en vivo

La demo reparte el trabajo entre la Jetson del Panther y un notebook. En la Jetson, dentro de `zed_dev`, `scripts/grabar_zed.py --servir 8765` deja la ZED abierta y entrega la imagen izquierda en resolución completa en `/captura.png`, sin profundidad ni seguimiento. En el notebook, conectado a la red del Panther, `python -m vpr.demo` pide una imagen en cada captura, la ubica con `Localizer` (DINOv2 en la CPU si no hay GPU) y muestra en `localhost:8800` la consulta, los candidatos con sus inliers, las líneas de los calces y el recorrido 1 con el lugar elegido. Para ensayar sin robot, `--consultas` toma las imágenes de otro recorrido armado con `armar_ruta.py`, que el mapa no conoce porque solo tiene las del recorrido 1, y como trae la posición alineada también muestra la distancia al lugar real. Cada captura se guarda con su figura y una fila en `capturas.csv`.

DINOv2 ViT-g hasta la capa 31 tarda en una CPU de 4 núcleos (Xeon a 2.3 GHz) unos 22 s por imagen a 600x960 y unos 5 s a 322x518, así que para la CPU conviene un mapa a menor resolución (a 360x576 fueron 6.2 s). El tiempo real del equipo se imprime al partir la demo. Los comandos para armar los mapas, preparar el notebook, grabar otro recorrido y correr la demo están en `docs/demo.md`.

## ROS 2 y simulación

`ros2/README.md` tiene la guía completa: instalación del workspace en el PC del AMTC y en la Jetson del Panther, la prueba en Gazebo (`ros2/demo_sim.sh campus`) y los pasos con el robot real. El nodo solo lee la imagen de la ZED y publica en sus propios tópicos (`/place_recognition/...`). No publica movimiento ni se suscribe a nada del Panther.

## De dónde sale cada número

Cada fila de `results/resultados.csv` trae el experimento, el dataset y todos los parámetros que la definen, más el commit del código, el tiempo por imagen y la memoria máxima de GPU. Para regenerar una fila basta correr su configuración con `python -m vpr.run <config>` (o `lanzar.sh`). `vpr/report.py` arma las tablas y, para E1, la comparación con el paper:

| Método (Tabla III del paper) | Baidu R@1 / R@5 | Gardens R@1 / R@5 |
|---|---|---|
| AnyLoc-VLAD-DINOv2 | 75.2 / 87.6 | 95.5 / 99.5 |
| DINOv2 CLS | 49.2 / 64.6 | 71.5 / 96.0 |

## Diferencias con la implementación original

- **VLAD vectorizado.** El original arma VLAD imagen por imagen con un tensor de residuos de P x K x D y un loop sobre los centros. Aquí se usa que la suma de residuos de un centro es (suma de sus parches) − n·centro, lo que se calcula para un lote completo con una suma por índices. El resultado coincide con el original a 1e-5 (`tests/test_vlad_vs_anyloc.py`).
- **k-means propio.** El original usa la biblioteca `fast_pytorch_kmeans`. Aquí hay un k-means esférico escrito desde cero, con k-means++, 3 reinicios, semilla fija y lectura por bloques desde la RAM cuando los parches no caben en la GPU. Su inercia queda a no más de 2 % de la de scikit-learn en los tests.
- **Red recortada.** Solo se ejecutan los bloques hasta el último que se necesita, y todas las capas y facetas pedidas salen de una sola pasada.
- **Ground truth de Gardens.** En vez de leer `gardens_gt.npy` de la versión de los autores, se calcula como ±2 cuadros sobre las secuencias alineadas.
- **Caché y CSV.** Cada experimento deja una fila por configuración con todos sus parámetros, y no recalcula lo que ya existe.

El protocolo de evaluación (splits, radio de 10 m en Baidu, tamaños 480x640, nativo y 320x320 del vocabulario, Recall dividido por el total de consultas) se tomó del código del original para que la comparación con su Tabla III sea directa.

## Procedencia

| Parte | Origen | Licencia |
|---|---|---|
| `vpr/`, `scripts/`, `configs/`, `tests/` (salvo lo de abajo) | escrito para este proyecto | |
| DINOv2, código y pesos | Meta, vía `torch.hub` en el commit `7764ea0f` | Apache 2.0 |
| `tests/test_vlad_vs_anyloc.py` | importa `demo/utilities.py` de AnyLoc (commit `a9fda68c`) solo como referencia numérica | BSD 3-Clause |
| `ransac_similarity` y `match_ratio` en `vpr/rerank.py` | adaptados de la Tarea 2 de EL7008 (genTransform, computeConsensus, filterMatches) | |
| XFeat, código y pesos | Potje et al. (verlab), clon local en el commit `e92685f5` | Apache 2.0 |
| `ros2/anyloc_sim/` | código de octubre de este proyecto (mundos, Panther, seguidor de ruta); solo cambió `live_eval.py` | |
| Mallas del Panther, la ZED X y el Ouster | Husarion y Stereolabs, ver `ros2/anyloc_sim/models/panther/NOTICE.md` | Apache 2.0 |
| `ros2/third_party/lio_sam_jazzy.patch` | parche propio sobre LIO-SAM (Shan et al., IROS 2020) | BSD 3-Clause (LIO-SAM) |
| Protocolo de evaluación | código y paper de AnyLoc | |
| Gardens Point Walking | Glover y Milford (QUT), Zenodo 4590133 | CC BY 4.0 |
| Baidu Mall | Sun et al., CVPR 2017 | la de los autores |
| 17 Places | Sahdev y Tsotsos (York University) | la de los autores |

El uso de asistencia de IA en el desarrollo se describe en `docs/anexo_ia.md`.
