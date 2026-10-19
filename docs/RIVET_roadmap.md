# RIVET — Roadmap

| # | Milestone | Status |
|---|---|---|
| M0 | Fusion design → URDF, validated in RViz | Done (2026-10-19), tag `m0-complete` |
| M1 | Robot in Gazebo Harmonic + ros2_control | Done (2026-10-19), tag `m1-complete` |
| M2 | MoveIt 2 (rail + arm planning) | Next |
| M3 | Workbench world (bench, pegboard, dock, tray, ArUco objects, camera) | |
| M4 | ArUco perception → object poses | |
| M5 | Fetch & Return + automatic hand-over detection | |
| M6 | Tool changer (suction, magnet, camera) | |
| M7 | Vise (third hand) | |
| M8 | Inspection + dimensional measurement | |
| M9 | Full demo + evaluation | |

## Repo layout
Repo `RIVET` is the colcon workspace: packages in `src/`, docs in `docs/`, `build/ install/ log/` git-ignored.

## M1 — Robot alive in Gazebo

Goal: robot spawns in Gazebo Harmonic, stands stable, every joint is commandable through controllers.

New package `rivet_gazebo` (world + launch); small changes to `rivet_description`.

| Step | Content | Done when |
|---|---|---|
| 1 Dependencies | `ros-jazzy-ros-gz`, `ros-jazzy-gz-ros2-control`, `ros-jazzy-ros2-controllers` | Gazebo opens in WSL with GPU rendering (not llvmpipe) |
| 2 Minimal world | Ground + simple table at 0.9 m; rail mounted on it (`mount_xyz:="0 0 0.9"`) | Robot appears on the table |
| 3 Spawn + bridge | `ros_gz_sim create` from `/robot_description`, `/clock` bridge | Robot spawns, sim time runs |
| 4 ros2_control | `sim_mode:=gz`; spawn `joint_state_broadcaster`, `rail_arm_controller`, `gripper_controller` | All three controllers active |
| 5 Motion test | Trajectories to all 7 joints, gripper open/close | Each joint reaches target without oscillation |
| 6 Stability test | Hold several poses (upright, far reach) for 60 s | Small drift, no jitter, acceptable real-time factor |
| 7 Test script | Python script running steps 5–6 and printing per-joint error | Repeatable after any URDF change |

Risks: mimic joint support in gz_ros2_control (fallback: drive both fingers explicitly); very light fingers (~10 g) causing instability (fallback: raise finger inertia in URDF only); gain/damping tuning; WSL rendering speed (fallback: headless server + RViz).

### M1 outcome

- New package `rivet_gazebo` (bench world, `sim.launch.py`, `/clock` bridge, `m1_motion_test.py`); `rivet_description` gained `mock.launch.py` and tested controller config.
- Motion test 35/35 PASS (0.5° / 1 mm), 60 s holds with zero drift, real-time factor ≈ 1.0 on WSL2.
- Mimic finger works through gz_ros2_control (`finger_right_joint` listed state-only in the ros2_control block); no inertia or damping changes were needed.
- Prismatic joints locked on their limits under DART velocity control; fixed with a 2 mm physics-limit margin applied only with `sim_mode:=gz`.
- The S7 audit pose reaches below the bench top, so the test uses a variant with J2 = 60°.
