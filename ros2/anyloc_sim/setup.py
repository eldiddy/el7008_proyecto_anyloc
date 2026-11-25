from glob import glob

from setuptools import setup

package_name = "anyloc_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/models/panther/meshes", glob("models/panther/meshes/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sebastián Calderón",
    maintainer_email="s.calderon.a@ug.uchile.cl",
    description="Simulación en Gazebo para probar AnyLoc",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "route_follower = anyloc_sim.route_follower:main",
            "make_world = anyloc_sim.make_world:main",
            "make_panther = anyloc_sim.make_panther:main",
            "make_mine = anyloc_sim.make_mine:main",
            "lidar_odometry = anyloc_sim.lidar_odometry:main",
            "live_eval = anyloc_sim.live_eval:main",
        ],
    },
)
