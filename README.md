# Bimanual Robotic Workspace & Collision Analysis
ROS 2 · MoveIt 2 · Python · C++ · NumPy · RViz

Code paths in this table are under `src/`.

| Feature | Where it lives |
|---|---|
| ROS 2 bimanual simulation, two 6-DoF manipulators | `bimanual_workspace/urdf_gen.py` (URDF/SRDF), `launch/bimanual.launch.py` |
| Forward + inverse kinematics, coordinated workspace analysis | `arm.py` (DH FK, analytic Jacobian, damped-least-squares IK), `bimanual.py` (`ik_coordinated`) |
| Homogeneous transforms, frame conversions, 3D EE position/orientation | `transforms.py`, `bimanual.py` (`fk_world`, `relative_ee_pose`, `ee_orientations_rpy`) |
| Self + inter-arm collision over 10,000+ joint configs with MoveIt 2 checking | `collision.py` (NumPy capsules), `bimanual_collision_cpp/src/collision_sweep.cpp` (MoveIt 2 `PlanningScene`) |
| 12 mounting configs, shared collision-free coverage vs baseline | `mounting.py`, `workspace.py`, `experiment.py` |

## Specification
* **Arms:** 2 × 6-DoF, UR5 DH parameters. Joint limits ±π, except shoulder pan ±90°.
* **Collision model:** one capsule per DH segment (radii 0.06, 0.055, 0.045, 0.04, 0.035, 0.035 m). URDF collision geometry is the same capsules (cylinder + 2 spheres), so NumPy and MoveIt/FCL see identical shapes.
* **Self-collision:** non-adjacent segment pairs (|i−j| ≥ 2). SRDF disables only adjacent-link pairs. **Inter-arm:** all 6×6 pairs.
* **World frame:** origin midway between bases, +x forward, +z up. Left base at y=+s/2, right at y=−s/2; toe-in yaws each base towards the centre line.
* **12 mountings:** separation {0.4, 0.6, 0.8, 1.0} m × toe-in {0°, 15°, 30°}. **Baseline:** 0.6 m, 0°.
* **Samples:** 10,000 uniform `(q_left, q_right)` pairs per mounting per seed, 5 seeds (600,000 evaluations total). All mountings share the same samples within a seed.
* **Metric:** voxelise the workspace (0.10 m). An arm covers a voxel if its end-effector lies in it in ≥1 collision-free sample. *Shared collision-free coverage* = voxels covered by both arms. Improvement = % change in that count vs baseline, mean ± std over seeds.

## Run
```bash
# pure Python (no ROS needed)
cd src/bimanual_workspace
PYTHONPATH=. python3 -m pytest tests -q
PYTHONPATH=. python3 -m bimanual_workspace.experiment --samples 10000 --seeds 5 --out results

# ROS 2 (Humble/Jazzy + MoveIt 2)
cd ~/bimanual_ws && colcon build && source install/setup.bash
ros2 launch bimanual_workspace bimanual.launch.py separation:=0.4 toe_in_deg:=0

# MoveIt 2 cross-check of the NumPy collision checker on identical samples
python3 -m bimanual_workspace.experiment --dump-config sep0.60_toe00 --dump-path /tmp/samples.csv
ros2 launch bimanual_workspace collision_sweep.launch.py separation:=0.6 toe_in_deg:=0
ros2 run bimanual_workspace compare_backends /tmp/samples.csv /tmp/moveit_flags.csv
```

## Run in Docker (no local ROS needed)
From the workspace root, in PowerShell:
```powershell
docker build -t bimanual-verify docker
# build + MoveIt 2 cross-check of all 12 mountings
docker run --rm -v "${PWD}/src:/src:ro" -v "${PWD}/docker:/scripts:ro" bimanual-verify bash /scripts/verify.sh
# RViz window (Windows 11 with WSLg)
docker run -d --name bimanual-rviz -e DISPLAY=:0 -e LIBGL_ALWAYS_SOFTWARE=1 -v /run/desktop/mnt/host/wslg/.X11-unix:/tmp/.X11-unix -v "${PWD}/src:/src:ro" -v "${PWD}/docker:/scripts:ro" bimanual-verify bash /scripts/rviz.sh separation:=0.4 toe_in_deg:=0
docker rm -f bimanual-rviz   # stop it
```

## Results
The best layout (0.4 m separation, 0° toe-in) gives **+22.8 ± 1.8%** shared collision-free coverage over the baseline at 0.10 m voxels (10,000 samples × 5 seeds).

| Separation | Toe-in | Collision rate | Inter-arm rate | Shared free voxels | vs baseline |
|---|---|---|---|---|---|
| 0.4 m | 0° | 39.9% | 10.7% | 1170.4 | **+22.8 ± 1.8%** |
| 0.4 m | 15° | 39.9% | 10.7% | 1146.8 | +20.3 ± 1.3% |
| 0.4 m | 30° | 39.8% | 10.8% | 1160.4 | +21.7 ± 2.3% |
| 0.6 m | 0° | 35.0% | 3.6% | 953.4 | baseline |
| 0.6 m | 15° | 35.0% | 3.6% | 933.6 | −2.1 ± 1.1% |
| 0.6 m | 30° | 35.0% | 3.6% | 954.0 | +0.1 ± 3.3% |
| 0.8 m | 0° | 33.4% | 1.5% | 669.0 | −29.8 ± 1.3% |
| 0.8 m | 15° | 33.4% | 1.5% | 656.2 | −31.2 ± 2.1% |
| 0.8 m | 30° | 33.4% | 1.4% | 679.6 | −28.7 ± 1.7% |
| 1.0 m | 0° | 32.5% | 0.3% | 421.4 | −55.8 ± 1.4% |
| 1.0 m | 15° | 32.5% | 0.3% | 427.0 | −55.2 ± 0.8% |
| 1.0 m | 30° | 32.5% | 0.3% | 444.0 | −53.4 ± 1.1% |

### Sensitivity to voxel size
Change vs baseline for the 0.4 m layouts (the baseline is recomputed at each voxel size):

| Voxel | 0° toe-in | 15° toe-in | 30° toe-in |
|---|---|---|---|
| 0.05 m | +33.5% | +30.1% | +28.2% |
| 0.08 m | +27.3% | +23.7% | +23.0% |
| 0.10 m (default) | +22.8% | +20.3% | +21.7% |
| 0.15 m | +21.9% | +21.8% | +23.3% |

The 0.4 m / 0° gain therefore ranges from 22% to 34%; quote it together with the voxel size. To reproduce, add `--voxel 0.05` (etc.) and a separate `--out` folder to the experiment command.

## Verification (2026-12-14)
* **NumPy core:** 17/17 tests pass (FK, Jacobian, IK round-trip, coordinated IK, transforms, segment distance, URDF/SRDF).
* **ROS 2 Jazzy + MoveIt 2 (Docker):** both packages build, with deprecation notes for `.h` headers. The visualisation launch renders in RViz.
* **Collision cross-check:** MoveIt/FCL and NumPy flags agree on 100% of 120,000 configurations (10,000 per mounting, seed 0). Both use the same capsule shapes, so this checks the implementation, not how well capsules match real UR5 meshes.

## Limitations
* No table or floor collision object, so arms can reach below the mounting surface.
* Toe-in had little effect compared with separation.
* Coverage comes from FK sampling only; IK is exercised by the tests.
* RViz animation interpolates between collision-free samples; the in-between motion is not collision-checked.
