# rivet_description

URDF/xacro description of **RIVET**, a rail-mounted engineering-workbench assistant arm. Generated from the Fusion 360 model `RIVET_robot` v11 ("M0 complete") and the tool designs (`RIVET_tool_suction` v2, `_magnet` v1, `_camera` v1).

## Quick start (ROS 2 Jazzy, WSL2)

```bash
# one-time dependencies
sudo apt install ros-jazzy-xacro ros-jazzy-robot-state-publisher \
  ros-jazzy-joint-state-publisher ros-jazzy-joint-state-publisher-gui ros-jazzy-rviz2

# put this folder in ~/rivet_ws/src/, then
cd ~/rivet_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch rivet_description display.launch.py
```

Move the sliders in the *Joint State Publisher* window. `finger_right_joint` follows `finger_left_joint` (mimic), so there is one gripper slider.

## Contents

| Path | What |
|---|---|
| `urdf/rivet.urdf.xacro` | Robot: 11 links, 9 moving joints + `gripper_mount`, frames `gripper_tcp` and `tool_mount` |
| `urdf/rivet.ros2_control.xacro` | ros2_control block. `sim_mode:=none` (default, RViz), `mock`, or `gz` (Gazebo Harmonic). Prepared for M1, not yet tested |
| `urdf/tools/rivet_tool.urdf.xacro` | Standalone tool model: `xacro rivet_tool.urdf.xacro tool:=suction\|magnet\|camera` |
| `meshes/visual/` | Fusion meshes (mm, world zero pose) |
| `meshes/collision/` | Convex hulls of the visual meshes |
| `meshes/tools/` | Tool meshes (mm, tool frame) |
| `config/tools.yaml` | Tool mass, COM, TCP / camera frame offsets |
| `config/ros2_controllers.yaml` | Controllers for M1 (not yet tested) |
| `launch/display.launch.py` | RViz + joint sliders. Args: `gui:=false`, `rviz:=false` |

xacro arguments: `sim_mode` (`none`/`mock`/`gz`), `mount_xyz` (rail pose in `world`, e.g. `"0 0 0.9"` when the bench top is at 0.9 m).

## Conventions

- `world` → `base_link` (rail, left end, bench top) → `carriage` (J0, +X) → `turret` (J1) → `upper_arm` (J2) → `forearm` (J3) → `wrist_1` (J4) → `wrist_2` (J5) → `flange` (J6) → `gripper_base` → fingers.
- +X along the rail, +Y toward the user, +Z up. Zero pose: carriage at the left end, arm straight up.
- Positive J2/J3/J5 tilt the arm toward the user (+Y).
- All link frames are axis-aligned with `world` at zero pose and sit on their joint axes. Meshes are stored in world millimetres; each visual/collision origin is the negative of its link frame position, with scale 0.001.

| Joint | Type | Axis | Limits | Effort | Velocity |
|---|---|---|---|---|---|
| rail_joint | prismatic | +X | 0 – 1.28 m | 50 N | 0.30 m/s |
| base_yaw_joint | revolute | +Z | ±170° | 5 Nm | 90°/s |
| shoulder_joint | revolute | −X | −90° – +105° | 15 Nm | 60°/s |
| elbow_joint | revolute | −X | ±120° | 7 Nm | 60°/s |
| wrist_roll_1_joint | revolute | +Z | ±180° | 1.5 Nm | 120°/s |
| wrist_pitch_joint | revolute | −X | ±120° | 1.5 Nm | 120°/s |
| wrist_roll_2_joint | revolute | +Z | ±180° | 1 Nm | 120°/s |
| finger_left_joint | prismatic | −X | 0 – 40 mm | 20 N | 50 mm/s |
| finger_right_joint | prismatic | +X | mimic of finger_left | | |

Shoulder and elbow limits are the measured collision-free limits (onset +105.66° and ±122.6°).

Frames: `gripper_tcp` = (0.06, 0, 0.805) m in `world` at zero pose; `tool_mount` = (0.06, 0, 0.795) m. A held tool's origin coincides with `tool_mount`; TCP offsets along +Z: suction 0.085 m, magnet 0.065 m, camera optical frame 0.063 m.

## Verification done before delivery

Expanded with xacro and checked numerically (57/57 passed):
- Zero-pose frames match the Fusion hand-off exactly.
- Forward kinematics reproduces seven poses measured in Fusion (S3–S7) within 1e-6 mm, including the S7 audit pose TCP (1124.207, 244.916, −95.100) mm.
- Wrist centre fixed under J4/J6 at J5 = 90°; finger gaps 0 / 30 / 80 mm at 0 / 15 / 40 mm per finger.
- Every visual mesh lands on its Fusion world bounding box; moving mass 2.915181 kg; all inertia tensors positive definite and physically consistent.

Not yet tested: RViz on a real ROS install (do this first), and the `mock`/`gz` ros2_control and controller config (M1).
