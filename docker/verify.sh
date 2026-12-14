#!/bin/bash
# Build both packages and cross-check MoveIt 2 (FCL) against NumPy on all 12 mountings.
# The sources are mounted read-only at /src; everything is built in /ws.
set -eo pipefail
source /opt/ros/jazzy/setup.bash

mkdir -p /ws/src /tmp/sweep
cp -r /src/bimanual_collision_cpp /ws/src/
mkdir /ws/src/bimanual_workspace
(cd /src/bimanual_workspace && tar cf - --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=samples.csv .) \
    | tar xf - -C /ws/src/bimanual_workspace

cd /ws
colcon build
source install/setup.bash

for sep in 0.40 0.60 0.80 1.00; do
  for toe in 00 15 30; do
    name="sep${sep}_toe${toe}"
    python3 -m bimanual_workspace.experiment --samples 10000 --dump-config "$name" --dump-path "/tmp/sweep/$name.numpy.csv" >/dev/null
    ros2 launch bimanual_workspace collision_sweep.launch.py separation:=$sep toe_in_deg:=$((10#$toe)) \
        samples_csv:="/tmp/sweep/$name.numpy.csv" output_csv:="/tmp/sweep/$name.moveit.csv" > "/tmp/sweep/$name.log" 2>&1
    echo "== $name"
    grep -o 'checked .*' "/tmp/sweep/$name.log"
    ros2 run bimanual_workspace compare_backends "/tmp/sweep/$name.numpy.csv" "/tmp/sweep/$name.moveit.csv"
  done
done
