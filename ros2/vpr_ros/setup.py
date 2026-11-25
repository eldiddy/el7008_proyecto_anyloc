from glob import glob

from setuptools import setup

package_name = "vpr_ros"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sebastián Calderón",
    maintainer_email="s.calderon.a@ug.uchile.cl",
    description="Reconocimiento de lugares con AnyLoc para el Panther",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "place_recognition = vpr_ros.place_recognition_node:main",
            "map_recorder = vpr_ros.map_recorder_node:main",
            "build_map = vpr_ros.build_map:main",
        ],
    },
)
