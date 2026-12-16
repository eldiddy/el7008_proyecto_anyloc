# Demo de AnyLoc en el Panther: comandos

La Jetson solo entrega la imagen de la cámara (`grabar_zed.py --servir`, dentro de zed_dev). Otro computador conectado a la red del Panther (el Zenbook en esta guía) pide la imagen, la ubica con AnyLoc y muestra todo en el navegador. Durante la demo ninguno de los dos necesita internet, solo la red del Panther.

La página tiene tres estados que se repiten:

1. **Cámara en vivo**, al centro, con el botón *Capturar consulta* al lado (también la barra espaciadora).
2. **Procesando**, con la consulta congelada y el tiempo que lleva.
3. **Resultado**: la consulta junto al lugar elegido (el botón *Mostrar calces* dibuja las líneas de los inliers), el recorrido 1 con ese lugar marcado y dos filas de candidatos, una en el orden de AnyLoc y otra después del re-ranking con XFeat. El candidato elegido va con marco azul en las dos filas, así se ve desde qué puesto subió. Si tiene menos de 15 inliers la página avisa que la verificación no confirma el lugar. *Volver a monitorear* (o la barra espaciadora) regresa a la cámara en vivo.

Los datos de la red del laboratorio van como marcadores: `<IP_PC_AMTC>`, `<USUARIO_PC>` y `<HOST_PC>` para el PC del AMTC, `<IP_JETSON>`, `<USUARIO_JETSON>` y `<HOST_JETSON>` para la Jetson del Panther, y `<HUELLA_SSH_JETSON>` para la huella de su clave SSH. Hay que reemplazarlos por los valores reales antes de copiar los comandos.

Cada bloque dice dónde va:

- **PC del AMTC**: el prompt dice `<USUARIO_PC>@<HOST_PC>`.
- **Zenbook**: tu terminal normal.
- **Jetson**: después del ssh, el prompt dice `<USUARIO_JETSON>@<HOST_JETSON>:~$`.
- **zed_dev**: dentro del contenedor, el prompt dice `root@<HOST_JETSON>:~#`.

---

## 1. Mapas en el PC del AMTC (una sola vez)

El mapa son las imágenes del recorrido 1 ya procesadas: el descriptor de cada una, el vocabulario de AnyLoc y los puntos para la verificación. Se arma con GPU y el Zenbook solo lo carga. Se arman dos, a 360x576 y a 600x960, porque en la CPU el tamaño de la imagen define cuánto tarda cada consulta.

**PC del AMTC**, primero revisar que la GPU no esté ocupada con la tesis:
```
nvidia-smi
```

```
tmux new -s mapas
```

```
source ~/venvs/anyloc/bin/activate
cd ~/anyloc-desde-cero
mkdir -p ~/mapas
python -m vpr.localizer build --route ~/rutas/campus --out ~/mapas/campus_360x576.pt --set resize=360x576 --set batch_size=2
python -m vpr.localizer eval --map ~/mapas/campus_360x576.pt --route ~/rutas/campus
python -m vpr.localizer build --route ~/rutas/campus --out ~/mapas/campus_600x960.pt --set resize=600x960 --set batch_size=2
python -m vpr.localizer eval --map ~/mapas/campus_600x960.pt --route ~/rutas/campus
ls -lh ~/mapas
```
Cada `eval` imprime una línea con R@1, R@5, R@10 y los milisegundos por consulta (AnyLoc capa 31, K 32, con XFeat), que sirven para elegir el mapa.

## 2. Preparar el Zenbook (en casa, con internet)

**Código.**
```
git clone https://github.com/eldiddy/el7008_proyecto_anyloc ~/anyloc-desde-cero
```

**Entorno.** torch para CPU pesa mucho menos que el de CUDA:
```
conda create -n el7008-anyloc python=3.12 -y
conda activate el7008-anyloc
pip install torch --index-url https://download.pytorch.org/whl/cpu
cd ~/anyloc-desde-cero
VENV=$CONDA_PREFIX bash scripts/setup_env.sh
```
El script clona DINOv2 y XFeat en `third_party/`. Al final avisa que torch no ve la GPU, lo que en el Zenbook es lo esperado.

**Mapas** (con la VPN CEC si no estás en el AMTC):
```
mkdir -p ~/mapas
```
```
scp <USUARIO_PC>@<IP_PC_AMTC>:~/mapas/campus_360x576.pt ~/mapas/
```
```
scp <USUARIO_PC>@<IP_PC_AMTC>:~/mapas/campus_600x960.pt ~/mapas/
```

**Recorrido 2 armado**, para ensayar (el recorrido 1 y el 2 ya están en `~/rutas`):
```
cd ~/anyloc-desde-cero
python scripts/armar_ruta.py --db ~/rutas/ruta_campus --query ~/rutas/ruta_campus_query --out ~/rutas/campus
```
Debe decir rotación -5.47° y 241 de 241 consultas con alguna imagen correcta a 5 m.

## 3. Ensayo con un recorrido grabado

**Zenbook**:
```
conda activate el7008-anyloc
cd ~/anyloc-desde-cero
python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --consultas ~/rutas/campus
```
La primera vez baja los pesos de DINOv2 ViT-g (varios GB, quedan en `~/.cache/torch/hub/checkpoints`). Después imprime `listo: una consulta tarda X s en cpu` y abre http://localhost:8800.

La "cámara en vivo" muestra la imagen del recorrido 2 que tomará la próxima captura, como si Pato hubiera dejado el robot en ese punto. En el resultado, la cruz azul del mapa es donde estaba de verdad, los marcos verdes y rojos dicen qué candidatos quedan a menos de 5 m y la página dice a cuántos metros quedó el lugar elegido (correcto si es menos de 5 m, el mismo criterio del Recall@1). El sistema nunca vio esas imágenes, porque el mapa solo tiene las del recorrido 1.

Se captura con el botón, con la barra espaciadora o con Enter en la terminal. Ctrl+C termina e imprime cuántas acertó. Todo queda en `~/anyloc-desde-cero/demo_capturas/<fecha>/` (la consulta, la figura de candidatos, la de calces y `capturas.csv`).

Probar también con `--map ~/mapas/campus_600x960.pt` y comparar el tiempo.

**Prueba sin internet.** Apagar el WiFi del Zenbook y lanzar de nuevo el mismo comando. Si parte y localiza, la demo no depende de internet.

## 4. Grabar el recorrido 3

Se graba igual que los recorridos 1 y 2, en otra carpeta. Si lo grabas a la hora en que será la presentación, el ensayo se parece más a la demo real.

**Zenbook**, conectado a la red del Panther, copiar el script a la Jetson:
```
scp ~/anyloc-desde-cero/scripts/grabar_zed.py <USUARIO_JETSON>@<IP_JETSON>:~/grabar_zed.py
```

```
ssh <USUARIO_JETSON>@<IP_JETSON>
```

**Jetson**:
```
docker ps --format '{{.Names}} {{.Status}}'
docker cp ~/grabar_zed.py zed_dev:/tmp/grabar_zed.py
docker exec zed_dev grep -m1 VERSION /tmp/grabar_zed.py
docker exec -it zed_dev bash
```
La versión debe ser `grabar_zed 16-dic-2026`.

**zed_dev**, con el robot en el punto de partida y la misma orientación de siempre:
```
mkdir -p /tmp/rutas/campus3
nohup python3 /tmp/grabar_zed.py --out /tmp/rutas/campus3 --split query --vista 8765 > /tmp/rutas/campus3/query.log 2>&1 &
```
```
tail -n 5 /tmp/rutas/campus3/query.log
```
Esperar `seguimiento: OK` y recién ahí manejar. Vista en vivo en http://<IP_JETSON>:8765.

Al volver al punto de partida, en **zed_dev**:
```
touch /tmp/rutas/campus3/PARAR
sleep 10; tail -n 4 /tmp/rutas/campus3/query.log
exit
```

**Jetson**, apenas termines (el /tmp de zed_dev se borra si el contenedor se reinicia):
```
docker cp zed_dev:/tmp/rutas/campus3 ~/ruta_campus3
ls ~/ruta_campus3/query | wc -l
```

**Zenbook**, en una terminal nueva:
```
scp -r <USUARIO_JETSON>@<IP_JETSON>:~/ruta_campus3 ~/rutas/
```
```
cd ~/anyloc-desde-cero
python scripts/armar_ruta.py --db ~/rutas/ruta_campus --query ~/rutas/ruta_campus3 --out ~/rutas/campus3
python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --consultas ~/rutas/campus3
```

## 5. Demo en vivo

**Zenbook**, conectado a la red del Panther:
```
ssh <USUARIO_JETSON>@<IP_JETSON>
```

**Jetson**:
```
docker ps --format '{{.Names}} {{.Status}}'
docker exec zed_dev grep -m1 VERSION /tmp/grabar_zed.py
docker exec -it zed_dev bash
```
Si la versión no es `grabar_zed 16-dic-2026` o el archivo no existe, copiarlo como en el paso 4. Con la versión anterior la demo funciona igual, pero la vista en vivo va más lenta.

**zed_dev** (revisar que no haya una grabación corriendo y lanzar la captura):
```
ps aux | grep [g]rabar_zed
nohup python3 /tmp/grabar_zed.py --out /tmp/demo --servir 8765 > /tmp/demo.log 2>&1 &
```
```
tail -n 3 /tmp/demo.log
```
Debe decir `grabar_zed 16-dic-2026: demo, capturas en ...`. Si además aparece `AVISO: la vista en vivo sigue en PNG`, la demo funciona igual, solo que la vista en vivo pesa más. En el navegador del Zenbook, http://<IP_JETSON>:8765 muestra la cámara con `DEMO: LISTA PARA CAPTURAR`.

**Zenbook**, en otra terminal, uno o dos minutos antes (cargar DINOv2 toma un rato):
```
conda activate el7008-anyloc
cd ~/anyloc-desde-cero
python -m vpr.demo --map ~/mapas/campus_360x576.pt --route ~/rutas/ruta_campus --jetson http://<IP_JETSON>:8765
```
Pato deja el robot donde quiera dentro del recorrido 1, se mira la cámara en vivo en la página y se captura. Con F11 el navegador queda en pantalla completa y el resultado cabe sin desplazarse. Al terminar, Ctrl+C en el Zenbook y en **zed_dev**:
```
touch /tmp/demo/PARAR
```

**Si el cálculo corre en otro computador de la red del robot**, el mismo comando lleva `--host 0.0.0.0 --sin-navegador`, y la página se abre desde el Zenbook en `http://<IP_DE_ESE_COMPUTADOR>:8800`. La vista en vivo la carga el navegador directo desde la Jetson, así que el Zenbook también tiene que estar en la red del Panther.

El robot se mueve con su control de siempre. Nada de esto publica en ROS ni toca `/panther/cmd_vel`.

---

## Si algo falla

| Mensaje | Qué pasa | Qué hacer |
|---|---|---|
| `no se pudo pedir la imagen a http://<IP_JETSON>:8765` | El Zenbook no llega a la Jetson o `--servir` no está corriendo | Revisar que el Zenbook esté en la red del Panther, abrir http://<IP_JETSON>:8765 en el navegador y en zed_dev `ps aux \| grep [g]rabar_zed` |
| `la Jetson respondió 503` | La cámara no entregó un cuadro en 10 s | `tail /tmp/demo.log`; si dice que no hay cuadros, revisar el cable, `touch /tmp/demo/PARAR` y relanzar |
| `el puerto 8765 está ocupado` | Sigue corriendo una grabación u otra demo | `touch /tmp/rutas/campus3/PARAR` o `touch /tmp/demo/PARAR`, esperar 10 s y relanzar |
| `no se pudo abrir la ZED ... ¿otro proceso la tiene tomada?` | Lo mismo, otra instancia tiene la cámara | Igual que la fila anterior |
| `no encuentro las imágenes del mapa` | Falta `--route` o la carpeta no tiene `db/` | `--route ~/rutas/ruta_campus` |
| `Address already in use` en el Zenbook | Ya hay una demo abierta | Cerrar la otra con Ctrl+C o agregar `--port 8801` |
| La página no se abre sola | | Abrir http://localhost:8800 a mano |
| La página dice `Sin imagen de la cámara` | El navegador no llega a http://<IP_JETSON>:8765 | Lo mismo que la primera fila; la página reintenta sola cada segundo |
| Se queda bajando algo sin internet | No se hizo el primer ensayo con internet | Hacer el paso 3 en casa antes de salir |
| `AVISO: la carpeta no trae alineacion.json` | Se pasó la carpeta del recorrido sin armar | Usar la salida de `armar_ruta.py` (`~/rutas/campus3`) |
| `docker ps` dice `Up` pocos segundos | zed_dev se reinició y borró /tmp | Volver a copiar `grabar_zed.py` (paso 4) |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Aviso del ssh | `ssh-keygen -f ~/.ssh/known_hosts -R <IP_JETSON>`; la huella correcta es `<HUELLA_SSH_JETSON>` |
