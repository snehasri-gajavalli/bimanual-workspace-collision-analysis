FROM moveit/moveit2:jazzy-release
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-rviz2 ros-jazzy-robot-state-publisher \
    python3-numpy python3-matplotlib python3-pytest \
    && rm -rf /var/lib/apt/lists/*
