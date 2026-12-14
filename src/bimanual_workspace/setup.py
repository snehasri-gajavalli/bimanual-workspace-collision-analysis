from glob import glob

from setuptools import find_packages, setup

package_name = "bimanual_workspace"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Maintainer",
    maintainer_email="you@example.com",
    description="Bimanual 6-DoF workspace and collision analysis",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "viz_node = bimanual_workspace.viz_node:main",
            "run_experiment = bimanual_workspace.experiment:main",
            "compare_backends = bimanual_workspace.compare_backends:main",
            "gen_urdf = bimanual_workspace.gen_cli:main",
        ],
    },
)
