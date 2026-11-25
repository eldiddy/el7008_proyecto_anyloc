"""`ros2 run vpr_ros build_map --route <ruta> --out <mapa.pt>` es lo mismo que
`python -m vpr.localizer build ...`. Se corre una vez por ruta, en el PC con
GPU o en la Jetson, antes de lanzar el nodo de localización.
"""
import sys

from vpr.localizer import main as localizer_main


def main():
    return localizer_main(["build"] + sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
