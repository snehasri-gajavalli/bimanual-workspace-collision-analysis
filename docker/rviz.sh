#!/bin/bash
# Build and open the RViz visualisation. Extra arguments go to the launch file,
# e.g.  separation:=0.4 toe_in_deg:=0
set -eo pipefail
source /opt/ros/jazzy/setup.bash

mkdir -p /ws/src/bimanual_workspace
(cd /src/bimanual_workspace && tar cf - --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=samples.csv .) \
    | tar xf - -C /ws/src/bimanual_workspace

cd /ws
colcon build --packages-select bimanual_workspace
source install/setup.bash
exec ros2 launch bimanual_workspace bimanual.launch.py "$@"
