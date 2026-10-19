# RIVET

**Rail-mounted Inspection & Vise arm with Exchangeable Tools** — a simulated assistant robot for a general engineering workbench.

A compact 6-DOF arm with a spherical wrist rides a 1.28 m linear rail along the back edge of a 160 × 70 cm bench (7 DOF in total). It has a permanent parallel gripper and picks up passive tools (suction cup, magnetic gripper, camera head) by gripping a standard grip block. It is designed for three jobs:

| Mode | What it does |
|---|---|
| **Fetch & Return** | Hands tools from a pegboard to the user and puts them back, with automatic hand-over detection |
| **Vise** | Holds a workpiece steady at a chosen pose, as a "third hand" |
| **Inspection** | Scans a workpiece with the camera head, stitches one image and checks 2D dimensions |

Simulation only. No heavy AI models: perception is ArUco + OpenCV, motion planning is MoveIt 2.

## Status

| # | Milestone | Status |
|---|---|---|
| M0 | Fusion 360 design → URDF, validated in RViz | Done |
| M1 | Robot in Gazebo Harmonic + ros2_control | Done |
| M2 | MoveIt 2 (rail + arm planning) | Next |
| M3 | Workbench world | |
| M4 | ArUco perception | |
| M5 | Fetch & Return + hand-over detection | |
| M6 | Tool changer | |
| M7 | Vise | |
| M8 | Inspection + measurement | |
| M9 | Demo + evaluation | |

Details: [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md).

## Requirements

- Ubuntu 24.04 (native or WSL2)
- ROS 2 Jazzy, Gazebo Harmonic

```bash
sudo apt install ros-jazzy-xacro ros-jazzy-robot-state-publisher \
  ros-jazzy-joint-state-publisher ros-jazzy-joint-state-publisher-gui ros-jazzy-rviz2 \
  ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control ros-jazzy-ros2-controllers ros-jazzy-controller-manager
```

## Quick start

The repository root is the colcon workspace.

```bash
git clone https://github.com/luminolous/RIVET.git
cd RIVET
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

| What | Command |
|---|---|
| Robot in RViz with joint sliders | `ros2 launch rivet_description display.launch.py` |
| ros2_control on mock hardware (no Gazebo) | `ros2 launch rivet_description mock.launch.py` |
| Robot on the bench in Gazebo, controllers active | `ros2 launch rivet_gazebo sim.launch.py` |
| Motion + hold test (with the simulation running) | `ros2 run rivet_gazebo m1_motion_test.py` |

## Packages

| Package | Contents |
|---|---|
| [`rivet_description`](src/rivet_description) | URDF/xacro, meshes, tool models, ros2_control config, RViz and mock launch |
| [`rivet_gazebo`](src/rivet_gazebo) | Gazebo world, simulation launch, ros_gz bridge config, M1 motion test |

## Documents

| File | Contents |
|---|---|
| [docs/RIVET_concept.md](docs/RIVET_concept.md) | Full concept: modes, architecture, evaluation |
| [docs/RIVET_M0_handoff.md](docs/RIVET_M0_handoff.md) | As-built robot: joints, limits, masses, frames |
| [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md) | Milestones |
| [docs/RIVET_fusion_design_spec.md](docs/RIVET_fusion_design_spec.md) | CAD design spec used for the Fusion 360 model |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
