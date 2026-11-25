"""Genera un mundo de mina subterránea para probar AnyLoc en condiciones difíciles.

Es un circuito de galerías (rectángulo de 80 x 40 m medido en el eje de la
galería) de 5 m de ancho y 4,5 m de alto, con estocadas ciegas a ambos lados,
una galería transversal que cruza el pilar central y equipos estacionados.
Las paredes usan pocas texturas de roca y shotcrete con malla y pernos que se
repiten, así que muchas zonas se parecen entre sí, como en una mina real.

Variantes (misma geometría, cambian la luz y el polvo):

  mine            luminarias de la mina encendidas, sin polvo (recorrido de referencia)
  mine_dark       solo los focos del robot
  mine_dust       luminarias encendidas y polvo en suspensión
  mine_dark_dust  solo los focos del robot y polvo (la peor condición)

El polvo usa el sistema de partículas de Gazebo. Las partículas se ven en las
cámaras y además dispersan los rayos del LiDAR y de la cámara de profundidad
(particle_scatter_ratio), igual que el polvo real.

No hay GNSS bajo tierra: el mundo no define coordenadas geográficas y el
Panther se lanza sin receptor GNSS. La pose para el mapa sale del LiDAR.

Uso: python3 make_mine.py --out ~/.cache/anyloc_sim
"""
import argparse
import os

import cv2
import numpy as np

from anyloc_sim.make_world import box

W, H = 80.0, 40.0            # circuito, medido en el eje de la galería (m)
WIDTH, HEIGHT = 5.0, 4.5     # sección de la galería
SEG = 5.0                    # largo de cada tramo de pared (m)
WALL = 0.5                   # espesor de las paredes
STUB = 10.0                  # largo de las estocadas ciegas
N_ROCK = 10                  # texturas de roca distintas (se repiten a propósito)

# estocadas: (galería, índice del tramo, lado). Lado "out" sale del circuito, "in" entra al pilar.
STUBS = [("S", 3, "out"), ("S", 9, "in"), ("S", 13, "out"), ("E", 3, "out"),
         ("N", 4, "out"), ("N", 11, "in"), ("N", 14, "out"), ("W", 5, "out")]
CROSS_X = W / 2              # galería transversal que une los tramos sur y norte
CROSS_I = int((CROSS_X - WIDTH / 2) // SEG)   # tramo de pared interior donde nace


# ------------------------------------------------------------------ texturas

def _noise(rng, size, octaves=5):
    """Ruido fractal en [0, 1] sumando ruido blanco suavizado a varias escalas."""
    img = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = 4 * 2 ** o
        layer = cv2.resize(rng.random((n, n)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        img += amp * layer
        total += amp
        amp *= 0.55
    img /= total
    return (img - img.min()) / (img.max() - img.min() + 1e-6)


def rock_texture(rng, size=512, shotcrete=False):
    """Roca (gris parduzco con grietas) o shotcrete (gris claro, liso) con malla y pernos."""
    n = _noise(rng, size)
    if shotcrete:
        base = np.array([150, 150, 145]) * (0.85 + 0.25 * n[..., None])
    else:
        tint = np.array([95, 105, 115]) + rng.integers(-15, 15, 3)        # BGR, roca algo parda
        base = tint * (0.45 + 0.9 * n[..., None])
    img = np.clip(base, 0, 255).astype(np.uint8)
    if not shotcrete:
        for _ in range(int(rng.integers(6, 14))):                         # grietas
            pts = np.cumsum(rng.integers(-25, 26, (8, 2)), axis=0) + rng.integers(0, size, 2)
            cv2.polylines(img, [pts.astype(np.int32)], False, (25, 25, 28), int(rng.integers(1, 4)))
    mesh = img.copy()                                                     # malla de acero, semitransparente
    step = size // 20
    for k in range(0, size, step):
        cv2.line(mesh, (k, 0), (k, size), (60, 62, 66), 1)
        cv2.line(mesh, (0, k), (size, k), (60, 62, 66), 1)
    img = cv2.addWeighted(img, 0.6, mesh, 0.4, 0)
    for _ in range(8):                                                    # placas de pernos (patrón irregular)
        x, y = (int(v) for v in rng.integers(20, size - 20, 2))
        cv2.rectangle(img, (x - 5, y - 5), (x + 5, y + 5), (50, 54, 58), -1)
        cv2.circle(img, (x, y), 2, (160, 160, 165), -1)
    return img


def sign_texture(text, bg, fg, size=(256, 512)):
    img = np.full((size[0], size[1], 3), bg, np.uint8)
    cv2.rectangle(img, (8, 8), (size[1] - 8, size[0] - 8), fg, 6)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 3.0, 6)
    scale = min(3.0, 3.0 * (size[1] - 40) / tw)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 6)
    cv2.putText(img, text, ((size[1] - tw) // 2, (size[0] + th) // 2), cv2.FONT_HERSHEY_DUPLEX, scale, fg, 6,
                cv2.LINE_AA)
    return img


def dust_texture(color, core_alpha, halo_alpha, core=0.12, size=128):
    """Mota de polvo: núcleo chico y opaco con un halo grande y tenue (color BGR ya incluido).

    El color va en la textura porque el render de partículas de Gazebo
    (ogre2) no aplica bien color_start/color_end sobre el material. Núcleo y
    halo van en la misma partícula porque con dos emisores (velo y motas)
    Gazebo ordena cada uno por separado y los cuadros de uno tapaban al otro.
    """
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    r = np.sqrt(xx ** 2 + yy ** 2) / (size / 2)
    alpha = core_alpha * np.exp(-(r / core) ** 2) + halo_alpha * np.clip(1 - r, 0, 1) ** 2
    img = np.zeros((size, size, 4), np.uint8)
    img[..., :3] = color
    img[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return img


# ------------------------------------------------------------------ SDF

def cylinder(name, pose, radius, length, color):
    r, g, b = color
    geom = f"<geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry>"
    return (f"<model name='{name}'><static>true</static><pose>{' '.join(map(str, pose))}</pose>"
            f"<link name='link'><visual name='v'>{geom}<material><ambient>{r} {g} {b} 1</ambient>"
            f"<diffuse>{r} {g} {b} 1</diffuse></material></visual></link></model>")


def point_light(name, x, y, z, rng_m=12.0):
    return (f"<light name='{name}' type='point'><pose>{x} {y} {z} 0 0 0</pose><diffuse>1.0 0.85 0.6 1</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular><attenuation><range>{rng_m}</range><constant>0.6</constant>"
            "<linear>0.12</linear><quadratic>0.03</quadratic></attenuation><cast_shadows>false</cast_shadows></light>")


def emitter(name, size, part, rate, life, texture, scatter):
    return (f"<particle_emitter name='{name}' type='box'><emitting>true</emitting>"
            f"<size>{size[0]} {size[1]} {size[2]}</size><particle_size>{part} {part} {part}</particle_size>"
            f"<lifetime>{life}</lifetime><rate>{rate}</rate><min_velocity>0.01</min_velocity>"
            f"<max_velocity>0.08</max_velocity><scale_rate>0.02</scale_rate>"
            f"<particle_scatter_ratio>{scatter}</particle_scatter_ratio>"
            f"<material><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>"
            f"<pbr><metal><albedo_map>{texture}</albedo_map></metal></pbr></material></particle_emitter>")


def dust_cloud(name, x, y, sx, sy, texture):
    """Nube de polvo en un tramo de galería (caja sx x sy x alto).

    Un solo emisor con ~4500 partículas vivas: el halo de cada una forma el
    velo de polvo y el núcleo se ve como una mota en suspensión.
    """
    # El emisor de ogre2 apunta en +x y reparte <size> como (ancho, alto, profundidad) respecto de esa
    # dirección: el 1.º valor queda en y, el 2.º en z y el 3.º en x del mundo. Altura de 0,5 a 4 m.
    size = (sy, HEIGHT - 1.0, sx)
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} {HEIGHT / 2 + 0.25} 0 0 0</pose>"
            f"<link name='link'>" + emitter("dust", size, 0.35, 450, 10, texture, 0.25)
            + "</link></model>")


def _material(texture):
    return (f"<material><diffuse>1 1 1 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
            f"<pbr><metal><albedo_map>{texture}</albedo_map><roughness>0.95</roughness>"
            f"<metalness>0</metalness></metal></pbr></material>")


def _part(name, pose, size, material):
    geom = f"<geometry><box><size>{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}</size></box></geometry>"
    p = " ".join(f"{v:.3f}" for v in pose)
    return (f"<collision name='{name}_c'><pose>{p}</pose>{geom}</collision>"
            f"<visual name='{name}_v'><pose>{p}</pose>{geom}{material}</visual>")


def rough_wall(name, cx, cy, size, face, tex, rng, roof=False):
    """Tramo de pared con bloques de roca que sobresalen hacia la galería.

    Una pared plana es degenerada para el LiDAR: a lo largo de la galería no
    hay nada que fije la posición y el ICP "patina" (pasa en túneles reales
    con shotcrete liso). Los bloques dan la rugosidad de una pared de roca y,
    de paso, hacen que cada tramo se vea algo distinto. `face` es la normal
    unitaria de la pared hacia el interior de la galería. Con `roof=True`
    se agregan también bloques que cuelgan del techo frente al tramo.
    """
    fx, fy = face
    ax, ay = abs(fy), abs(fx)                         # dirección a lo largo de la pared
    length = size[0] if fx == 0 else size[1]
    mat = _material(tex)
    parts = [_part("wall", (0, 0, 0, 0, 0, 0), size, mat)]
    for k in range(int(rng.integers(4, 8))):
        s, d = rng.uniform(-length / 2, length / 2), rng.uniform(0.15, 0.6)
        la, h = rng.uniform(0.5, 1.8), rng.uniform(0.4, 3.0)
        z = rng.uniform(h / 2, HEIGHT - h / 2) - HEIGHT / 2
        off = WALL / 2 + d / 2 - 0.05
        bsize = (la, d, h) if fx == 0 else (d, la, h)
        parts.append(_part(f"b{k}", (ax * s + fx * off, ay * s + fy * off, z, rng.uniform(-0.15, 0.15),
                                     rng.uniform(-0.15, 0.15), rng.uniform(-0.3, 0.3)), bsize, mat))
    if roof:
        for k in range(2):
            s, d, la, lw = rng.uniform(-length / 2, length / 2), rng.uniform(0.15, 0.45), \
                           rng.uniform(0.8, 2.0), rng.uniform(0.8, 2.0)
            off = WALL / 2 + rng.uniform(0.8, WIDTH - 0.8)
            bsize = (la, lw, d) if fx == 0 else (lw, la, d)
            parts.append(_part(f"r{k}", (ax * s + fx * off, ay * s + fy * off, HEIGHT / 2 - d / 2 + 0.05,
                                         0, 0, rng.uniform(-0.5, 0.5)), bsize, mat))
    return (f"<model name='{name}'><static>true</static><pose>{cx:.3f} {cy:.3f} {HEIGHT / 2} 0 0 0</pose>"
            f"<link name='link'>{''.join(parts)}</link></model>")


def tunnel_walls(tex):
    """Paredes de las cuatro galerías en tramos de SEG metros, dejando los huecos de las estocadas.

    Devuelve (modelos, puntos de entrada de las estocadas) para ubicar letreros y luces.
    """
    rng = np.random.default_rng(3)
    out, mouths = [], []
    off = WIDTH / 2 + WALL / 2
    stubs = {(g, i, side) for g, i, side in STUBS}
    cross = {("S", CROSS_I, "in"), ("N", CROSS_I, "in")}
    # galería: (origen del eje, dirección, largo exterior, largo interior, normal hacia afuera)
    galleries = {"S": ((0, 0), (1, 0), W, (0, -1)), "E": ((W, 0), (0, 1), H, (1, 0)),
                 "N": ((W, H), (-1, 0), W, (0, 1)), "W": ((0, H), (0, -1), H, (-1, 0))}
    for g, ((x0, y0), (dx, dy), length, (nx, ny)) in galleries.items():
        # la pared exterior se alarga un espesor en cada extremo para cerrar las esquinas
        for side, sign, start, span in (("out", 1, -WIDTH / 2 - WALL, length + WIDTH + 2 * WALL),
                                        ("in", -1, WIDTH / 2, length - WIDTH)):
            n_seg = int(round(span / SEG))
            for i in range(n_seg):
                s = start + (i + 0.5) * span / n_seg
                cx, cy = x0 + dx * s + sign * nx * off, y0 + dy * s + sign * ny * off
                if (g, i, side) in stubs or (g, i, side) in cross:
                    mouths.append((g, i, side, cx, cy, sign * nx, sign * ny))
                    continue
                size = (span / n_seg, WALL, HEIGHT) if dx else (WALL, span / n_seg, HEIGHT)
                t = tex[int(rng.integers(len(tex)))]
                out.append(rough_wall(f"w_{g}{side}{i}", cx, cy, size, (-sign * nx, -sign * ny), t, rng,
                                      roof=side == "out"))
    return out, mouths


def stub_walls(name, cx, cy, nx, ny, length, tex, rng, closed=True):
    """Estocada ciega de `length` m hacia (nx, ny) desde la boca (cx, cy)."""
    out = []
    ax, ay = cx + nx * length / 2, cy + ny * length / 2
    px, py = -ny, nx                                       # perpendicular, hacia los lados
    for k, sgn in (("a", 1), ("b", -1)):
        sx, sy = (length, WALL) if nx else (WALL, length)
        x, y = ax + sgn * px * (WIDTH / 2 + WALL / 2), ay + sgn * py * (WIDTH / 2 + WALL / 2)
        out.append(rough_wall(f"{name}_{k}", x, y, (sx, sy, HEIGHT), (-sgn * px, -sgn * py),
                              tex[int(rng.integers(len(tex)))], rng, roof=k == "a"))
    if closed:
        ex, ey = cx + nx * (length - WALL / 2), cy + ny * (length - WALL / 2)
        size = (WALL, WIDTH + 2 * WALL, HEIGHT) if nx else (WIDTH + 2 * WALL, WALL, HEIGHT)
        out.append(rough_wall(f"{name}_end", ex, ey, size, (-nx, -ny), tex[int(rng.integers(len(tex)))], rng))
    return out


def services(prefix):
    """Ducto de ventilación, tuberías y bandeja de cables a lo largo del circuito."""
    out = []
    for g, (x0, y0, x1, y1) in {"S": (0, 0, W, 0), "E": (W, 0, W, H), "N": (W, H, 0, H), "W": (0, H, 0, 0)}.items():
        length = abs(x1 - x0) + abs(y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        horiz = y0 == y1
        # ducto flexible amarillo en el techo, cargado hacia el lado exterior
        nx, ny = {"S": (0, -1), "E": (1, 0), "N": (0, 1), "W": (-1, 0)}[g]
        rot = "0 1.5708 0" if horiz else "1.5708 0 0"
        dx, dy = nx * 1.2, ny * 1.2
        out.append(cylinder(f"{prefix}duct{g}", (cx + dx, cy + dy, HEIGHT - 0.7, *map(float, rot.split())), 0.45,
                            length, (0.85, 0.65, 0.05)))
        # tuberías de agua y aire en la pared interior
        for k, (z, col, r) in enumerate(((1.0, (0.1, 0.1, 0.1), 0.08), (1.35, (0.15, 0.35, 0.7), 0.1))):
            px, py = -nx * (WIDTH / 2 - 0.2), -ny * (WIDTH / 2 - 0.2)
            out.append(cylinder(f"{prefix}pipe{g}{k}", (cx + px, cy + py, z, *map(float, rot.split())), r, length, col))
        # bandeja de cables en la pared exterior
        sx, sy = (length, 0.3) if horiz else (0.3, length)
        out.append(box(f"{prefix}tray{g}", (cx + nx * (WIDTH / 2 - 0.2), cy + ny * (WIDTH / 2 - 0.2), 3.0, 0, 0, 0),
                       (sx, sy, 0.08), color=(0.35, 0.35, 0.35)))
    return out


def equipment(mouths):
    """Equipos estacionados dentro de estocadas: cargador LHD, refugio y subestación eléctrica."""
    at = {(g, i, side): (cx, cy, nx, ny) for g, i, side, cx, cy, nx, ny in mouths}

    def item(name, key, depth, z, along, across, high, color):
        """Caja a `depth` m dentro de la estocada; `along` se mide en la dirección de la estocada."""
        cx, cy, nx, ny = at[key]
        size = (along, across, high) if nx else (across, along, high)
        return box(name, (cx + nx * depth, cy + ny * depth, z, 0, 0, 0), size, color=color)

    return [item("lhd_body", ("S", 3, "out"), 6.5, 1.2, 6.0, 2.6, 1.6, (0.9, 0.7, 0.05)),     # cargador LHD
            item("lhd_cab", ("S", 3, "out"), 7.5, 2.4, 1.6, 1.0, 1.0, (0.2, 0.2, 0.2)),
            item("lhd_bucket", ("S", 3, "out"), 3.0, 0.7, 1.0, 2.8, 1.0, (0.35, 0.3, 0.25)),
            item("refuge", ("N", 4, "out"), 6.5, 1.3, 6.0, 2.4, 2.6, (0.9, 0.9, 0.9)),          # refugio
            item("substation", ("W", 5, "out"), 6.0, 1.0, 3.0, 2.0, 2.0, (0.45, 0.47, 0.5))]   # subestación


def build(out_dir):
    tex_dir = os.path.join(out_dir, "mine_textures")
    os.makedirs(tex_dir, exist_ok=True)
    rng = np.random.default_rng(11)
    tex = []
    for k in range(N_ROCK):
        path = os.path.join(tex_dir, f"rock{k}.jpg")
        cv2.imwrite(path, rock_texture(np.random.default_rng(100 + k), shotcrete=k % 3 == 2),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        tex.append(path)
    dust = os.path.join(tex_dir, "dust.png")
    cv2.imwrite(dust, dust_texture((140, 155, 170), 200, 28))

    static, lights = [], []
    walls, mouths = tunnel_walls(tex)
    static += walls
    signs = {"S": ("XC-{:02d}", (0, 200, 255)), "E": ("NV-1250 E{:d}", (255, 255, 255)),
             "N": ("XC-{:02d}", (0, 200, 255)), "W": ("RAMPA {:d}", (60, 200, 60))}
    for k, (g, i, side, cx, cy, nx, ny) in enumerate(mouths):
        through = (g, i, side) in {("S", CROSS_I, "in"), ("N", CROSS_I, "in")}
        if through and g == "N":
            continue                                               # la transversal se construye una vez, desde el sur
        length = H - WIDTH if through else STUB
        static += stub_walls(f"xc{k}", cx - nx * WALL / 2, cy - ny * WALL / 2, nx, ny, length, tex, rng,
                             closed=not through)
        # letrero junto a la boca, en la pared de la galería
        fmt, color = signs[g]
        img = sign_texture(fmt.format(k + 1), (20, 20, 20) if color != (255, 255, 255) else (40, 90, 30), color)
        path = os.path.join(tex_dir, f"sign{k}.png")
        cv2.imwrite(path, img)
        px, py = -ny, nx
        sx, sy = cx + px * (SEG / 2 + 0.6) - nx * 0.28, cy + py * (SEG / 2 + 0.6) - ny * 0.28
        size = (0.05, 1.2, 0.6) if nx else (1.2, 0.05, 0.6)
        static.append(box(f"sign{k}", (round(sx, 3), round(sy, 3), 2.2, 0, 0, 0), size, texture=path))
        lights.append(point_light(f"lamp_xc{k}", cx - nx * 1.5, cy - ny * 1.5, HEIGHT - 0.3))
    for k, (x, y) in enumerate(((0, 0), (W, 0), (W, H), (0, H))):              # luces en las esquinas
        lights.append(point_light(f"lamp_c{k}", x, y, HEIGHT - 0.3))
    static += services("s_") + equipment(mouths)
    # techo único sobre todo el circuito
    static.append(box("roof", (W / 2, H / 2, HEIGHT + 0.25, 0, 0, 0), (W + 40, H + 40, 0.5), color=(0.2, 0.2, 0.2)))

    # nubes de polvo en tres zonas del circuito (carguío, esquina NE y galería oeste)
    dusts = [dust_cloud("dust_s", 20.0, 0.0, 20.0, WIDTH, dust),
             dust_cloud("dust_ne", W, H - 12.0, WIDTH, 20.0, dust),
             dust_cloud("dust_w", 0.0, H / 2, WIDTH, 20.0, dust)]

    for name, infra, dusty in (("mine", True, False), ("mine_dark", False, False),
                               ("mine_dust", True, True), ("mine_dark_dust", False, True)):
        world = f"""<?xml version="1.0"?>
<sdf version="1.9">
<world name="anyloc_world">
  <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <plugin filename="gz-sim-particle-emitter-system" name="gz::sim::systems::ParticleEmitter"/>
  <scene><ambient>0.02 0.02 0.02 1</ambient><background>0 0 0 1</background><shadows>false</shadows><grid>false</grid></scene>
  <model name="ground"><static>true</static><link name="link">
    <collision name="c"><geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry></collision>
    <visual name="v"><geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry>
      <material><ambient>0.09 0.08 0.07 1</ambient><diffuse>0.09 0.08 0.07 1</diffuse></material></visual>
  </link></model>
  {''.join(static)}
  {''.join(lights) if infra else ''}
  {''.join(dusts) if dusty else ''}
</world>
</sdf>
"""
        with open(os.path.join(out_dir, f"{name}.sdf"), "w") as f:
            f.write(world)
    print(f"mina con {len(walls)} tramos de pared y {len(mouths)} estocadas en {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/anyloc_sim"))
    build(ap.parse_args().out)


if __name__ == "__main__":
    main()
