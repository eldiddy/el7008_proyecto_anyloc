"""Genera el mundo de Gazebo tipo campus para probar AnyLoc sin el robot.

El mundo es una calle cerrada rectangular de 60 x 30 m con edificios a
ambos lados. Cada fachada tiene una textura procedural distinta (ladrillo,
ventanas, murales con un código grande), para que haya información visual
que reconocer. Se generan dos versiones con la misma geometría:

  campus_day.sdf    sol, cielo claro, faroles apagados
  campus_night.sdf  sin sol, luz ambiente baja y faroles encendidos

Aliasing perceptual a propósito: el tramo norte recorrido hacia el oeste
replica la secuencia de fachadas, códigos y alturas del tramo sur recorrido
hacia el este, así que esas dos zonas se ven casi iguales desde el robot
(solo cambian los árboles, faroles y el fondo). Sirve
para estudiar casos de falla (Parte 3).

Todo es determinista (semilla fija) y no descarga modelos de internet.
Uso: python3 make_world.py --out ~/.cache/anyloc_sim
"""
import argparse
import os

import cv2
import numpy as np

W, H = 60.0, 30.0            # tamaño del rectángulo de la ruta (m)
SEG = 7.5                    # largo de cada edificio a lo largo de la calle (m)
SETBACK = 5.5                # distancia de la fachada al centro de la calle (m)
DEPTH = 4.0                  # profundidad de cada edificio (m)
LAT0, LON0 = -33.4578, -70.6631   # origen geográfico del mundo (GNSS simulado)


# ------------------------------------------------------------------ texturas

def _text(img, txt, scale, color, thick):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    org = ((img.shape[1] - tw) // 2, (img.shape[0] + th) // 2)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def facade(kind, rng, label, size=512):
    """Textura BGR de una fachada. kind: brick | windows | mural."""
    base = tuple(int(c) for c in rng.integers(60, 220, 3))
    img = np.full((size, size, 3), base, np.uint8)
    if kind == "brick":
        bh, bw = int(rng.integers(18, 30)), int(rng.integers(40, 70))
        for r, y in enumerate(range(0, size, bh)):
            shift = (bw // 2) * (r % 2)
            for x in range(-bw, size, bw):
                tone = np.clip(np.array(base) + rng.integers(-35, 35, 3), 0, 255)
                cv2.rectangle(img, (x + shift, y), (x + shift + bw - 3, y + bh - 3), tone.tolist(), -1)
    elif kind == "windows":
        rows, cols = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        glass = tuple(int(c) for c in rng.integers(20, 120, 3))
        mx, my = size // (cols * 4), size // (rows * 4)
        for i in range(rows):
            for j in range(cols):
                x0 = j * size // cols + mx
                y0 = i * size // rows + my
                x1 = (j + 1) * size // cols - mx
                y1 = (i + 1) * size // rows - my
                cv2.rectangle(img, (x0, y0), (x1, y1), glass, -1)
                cv2.rectangle(img, (x0, y0), (x1, y1), (230, 230, 230), 4)
    else:                                                    # mural
        for _ in range(int(rng.integers(6, 12))):
            c = tuple(int(v) for v in rng.integers(0, 255, 3))
            p = tuple(int(v) for v in rng.integers(0, size, 2))
            if rng.random() < 0.5:
                cv2.circle(img, p, int(rng.integers(30, 120)), c, -1)
            else:
                q = tuple(int(v) for v in rng.integers(0, size, 2))
                cv2.rectangle(img, p, q, c, -1)
    # código del edificio, como los letreros reales del campus
    plate = img[size // 2 - 60: size // 2 + 60, size // 2 - 150: size // 2 + 150]
    plate[:] = (240, 240, 240)
    _text(plate, label, 2.6, (20, 20, 20), 5)
    noise = rng.normal(0, 6, img.shape)                      # suciedad leve
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ SDF

def box(name, pose, size, color=None, texture=None, static=True):
    if texture:
        material = (f"<material><diffuse>1 1 1 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
                    f"<pbr><metal><albedo_map>{texture}</albedo_map><roughness>0.9</roughness>"
                    f"<metalness>0</metalness></metal></pbr></material>")
    else:
        r, g, b = color
        material = f"<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material>"
    geom = f"<geometry><box><size>{size[0]} {size[1]} {size[2]}</size></box></geometry>"
    return (f"<model name='{name}'><static>{str(static).lower()}</static><pose>{' '.join(map(str, pose))}</pose>"
            f"<link name='link'><collision name='c'>{geom}</collision>"
            f"<visual name='v'>{geom}{material}</visual></link></model>")


def tree(name, x, y, h):
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} 0 0 0 0</pose><link name='link'>"
            f"<visual name='trunk'><pose>0 0 {h / 2} 0 0 0</pose><geometry><cylinder><radius>0.15</radius>"
            f"<length>{h}</length></cylinder></geometry><material><diffuse>0.35 0.22 0.1 1</diffuse>"
            f"<ambient>0.35 0.22 0.1 1</ambient></material></visual>"
            f"<visual name='crown'><pose>0 0 {h + 0.8} 0 0 0</pose><geometry><sphere><radius>1.3</radius>"
            f"</sphere></geometry><material><diffuse>0.15 0.45 0.15 1</diffuse><ambient>0.15 0.45 0.15 1</ambient>"
            f"</material></visual></link></model>")


def lamp(name, x, y, on):
    light = ("<light name='bulb' type='point'><pose>0 0 4.2 0 0 0</pose><diffuse>0.9 0.7 0.4 1</diffuse>"
             "<specular>0.2 0.2 0.2 1</specular><attenuation><range>10</range><constant>1.0</constant>"
             "<linear>0.25</linear><quadratic>0.06</quadratic></attenuation><cast_shadows>false</cast_shadows>"
             "</light>") if on else ""
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} 0 0 0 0</pose><link name='link'>"
            f"<visual name='pole'><pose>0 0 2.1 0 0 0</pose><geometry><cylinder><radius>0.06</radius>"
            f"<length>4.2</length></cylinder></geometry><material><diffuse>0.2 0.2 0.2 1</diffuse></material>"
            f"</visual>{light}</link></model>")


def street_buildings(rng, tex_dir):
    """Lista de edificios (nombre, pose, tamaño, ruta de textura).

    Para cada tramo de la calle se ubican fachadas a la izquierda y a la
    derecha del sentido de avance. El tramo norte copia al sur (aliasing),
    reflejado para que se vea igual al recorrerlo en sentido contrario.
    """
    kinds = ["brick", "windows", "mural"]
    out, n_label = [], [0]

    def new_spec():
        n_label[0] += 1
        label = f"{chr(65 + n_label[0] // 10)}{n_label[0] % 10}{int(rng.integers(0, 9))}"
        return dict(kind=kinds[int(rng.integers(0, 3))], h=float(rng.uniform(4, 9)),
                    seed=int(rng.integers(1e9)), label=label)

    def add(name, cx, cy, sx, sy, spec):
        img = facade(spec["kind"], np.random.default_rng(spec["seed"]), spec["label"])
        path = os.path.join(tex_dir, f"{name}.png")
        cv2.imwrite(path, img)
        out.append((name, (round(cx, 3), round(cy, 3), round(spec["h"] / 2, 3), 0, 0, 0),
                    (round(sx, 3), round(sy, 3), round(spec["h"], 3)), path))

    off = SETBACK + DEPTH / 2
    n_x, n_y = int(W // SEG), int(H // SEG)
    # La manzana interior va de SETBACK a W - SETBACK: los tramos de las esquinas
    # solo llevan edificios por fuera, para no invadir la calle perpendicular.
    inner = lambda k, n: 0 < k < n - 1
    for i in range(n_x):
        left, right = new_spec(), new_spec()
        # tramo sur, robot hacia +x: izquierda (interior) y > 0, derecha (exterior) y < 0
        if inner(i, n_x):
            add(f"S{i}L", (i + 0.5) * SEG, off, SEG - 0.6, DEPTH, left)
        add(f"S{i}R", (i + 0.5) * SEG, -off, SEG - 0.6, DEPTH, right)
        # gemelos del tramo norte, robot hacia -x: izquierda (interior) y < H, derecha (exterior) y > H.
        # Mismo lado y mismo orden de avance que en el sur, así la vista desde el robot se repite.
        if inner(i, n_x):
            add(f"N{i}L", W - (i + 0.5) * SEG, H - off, SEG - 0.6, DEPTH, left)
        add(f"N{i}R", W - (i + 0.5) * SEG, H + off, SEG - 0.6, DEPTH, right)
    # tramos este (robot hacia +y) y oeste (hacia -y): edificios únicos; izquierda = interior
    for j in range(n_y):
        if inner(j, n_y):
            add(f"E{j}L", W - off, (j + 0.5) * SEG, DEPTH, SEG - 0.6, new_spec())
            add(f"W{j}L", off, H - (j + 0.5) * SEG, DEPTH, SEG - 0.6, new_spec())
        add(f"E{j}R", W + off, (j + 0.5) * SEG, DEPTH, SEG - 0.6, new_spec())
        add(f"W{j}R", -off, H - (j + 0.5) * SEG, DEPTH, SEG - 0.6, new_spec())
    return out


def build(out_dir):
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    buildings = street_buildings(np.random.default_rng(7), tex_dir)

    static = []
    for name, pose, size, tex in buildings:
        static.append(box(name, pose, size, texture=tex))
    # calle (franja oscura) y veredas
    for name, pose, size in (("road_s", (W / 2, 0, 0.005), (W + 6, 6, 0.01)),
                             ("road_n", (W / 2, H, 0.005), (W + 6, 6, 0.01)),
                             ("road_w", (0, H / 2, 0.005), (6, H, 0.01)),
                             ("road_e", (W, H / 2, 0.005), (6, H, 0.01))):
        static.append(box(name, (*pose, 0, 0, 0), size, color=(0.18, 0.18, 0.2)))
    # hitos distintivos en esquinas (torre roja y escultura amarilla)
    static.append(box("tower", (-6, -6, 7, 0, 0, 0.4), (2.5, 2.5, 14), color=(0.7, 0.1, 0.1)))
    static.append(box("sculpture", (W + 6, H + 6, 1.5, 0.3, 0.2, 0.7), (1.2, 3, 3), color=(0.9, 0.8, 0.1)))
    trees = [tree(f"tree{i}", x, y, 2.5 + (i % 3) * 0.5)
             for i, (x, y) in enumerate([(8, 8), (52, 8), (52, 22), (8, 22), (-4, 33), (64, -4),
                                          (30, -10.5), (-10.5, 15), (30, 40.5)])]
    lamps = [(x, y) for x in np.arange(5, W, 10) for y in (-3.4, H + 3.4)] + \
            [(x, y) for x in (-3.4, W + 3.4) for y in np.arange(7.5, H, 10)]

    for mode in ("day", "night"):
        day = mode == "day"
        sun = ("<light type='directional' name='sun'><cast_shadows>true</cast_shadows><pose>0 0 30 0 0 0</pose>"
               "<diffuse>0.9 0.9 0.85 1</diffuse><specular>0.2 0.2 0.2 1</specular>"
               "<direction>-0.4 0.3 -0.9</direction></light>") if day else ""
        ambient = "0.55 0.55 0.55 1" if day else "0.03 0.03 0.05 1"
        bg = "0.6 0.75 0.95 1" if day else "0.02 0.02 0.05 1"
        lamp_sdf = "".join(lamp(f"lamp{i}", x, y, not day) for i, (x, y) in enumerate(lamps))
        world = f"""<?xml version="1.0"?>
<sdf version="1.9">
<world name="anyloc_world">
  <physics name="1ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
  <!-- origen del mundo en coordenadas geográficas (aprox. FCFM, Beauchef 851) para el GNSS simulado -->
  <spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
    <latitude_deg>{LAT0}</latitude_deg><longitude_deg>{LON0}</longitude_deg><elevation>540</elevation><heading_deg>0</heading_deg>
  </spherical_coordinates>
  <scene><ambient>{ambient}</ambient><background>{bg}</background><shadows>{str(day).lower()}</shadows></scene>
  {sun}
  <model name="ground"><static>true</static><link name="link">
    <collision name="c"><geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry></collision>
    <visual name="v"><geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry>
      <material><ambient>0.3 0.4 0.25 1</ambient><diffuse>0.3 0.4 0.25 1</diffuse></material></visual>
  </link></model>
  {''.join(static)}
  {''.join(trees)}
  {lamp_sdf}
</world>
</sdf>
"""
        with open(os.path.join(out_dir, f"campus_{mode}.sdf"), "w") as f:
            f.write(world)
    print(f"mundos y {len(buildings)} texturas en {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/anyloc_sim"))
    build(ap.parse_args().out)


if __name__ == "__main__":
    main()
