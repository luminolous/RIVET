# rivet_gazebo

Gazebo Harmonic simulation for **RIVET**: the bench world, the simulation launch file, the ros_gz bridge configuration and the M1 motion/stability test.

## Contents

| Path | What |
|---|---|
| `worlds/rivet_bench_m1.sdf` | M1 world: ground, sun, static bench 1.60 × 0.70 m with the top at z = 0.9 m. Physics step 1 ms |
| `launch/sim.launch.py` | Starts Gazebo, spawns the robot on the bench and activates its controllers |
| `config/ros_gz_bridge.yaml` | Bridged topics: `/clock` (Gazebo → ROS) |
| `scripts/m1_motion_test.py` | Repeatable motion and hold test with PASS/FAIL report |

Bench placement in `world`: x −0.10…1.50 m, y −0.05…0.65 m. The rail runs centred along the back edge with its left end at the origin, so the robot is spawned with `mount_xyz:="0 0 0.9"`.

## Simulation

```bash
ros2 launch rivet_gazebo sim.launch.py
ros2 launch rivet_gazebo sim.launch.py gui:=false use_rviz:=true   # headless server, watch in RViz
```

| Argument | Default | Description |
|---|---|---|
| `world` | `worlds/rivet_bench_m1.sdf` | Path to the world SDF file |
| `gui` | `true` | Start the Gazebo GUI (`false` = server only) |
| `use_rviz` | `false` | Start RViz with the `rivet_description` config |

Start-up sequence:

1. `GZ_SIM_RESOURCE_PATH` is extended so Gazebo finds the `package://rivet_description` meshes.
2. Gazebo starts with the world (`ros_gz_sim/gz_sim.launch.py`); `robot_state_publisher` publishes the URDF with `sim_mode:=gz`.
3. `ros_gz_sim create` spawns the robot from `/robot_description`; the `world_to_base` joint fixes the rail to the world.
4. After the spawn finishes: `joint_state_broadcaster`, then `rail_arm_controller` and `gripper_controller`.

All nodes use simulation time.

### Controller interfaces

| Controller | Interface |
|---|---|
| `rail_arm_controller` | `control_msgs/action/FollowJointTrajectory` on `/rail_arm_controller/follow_joint_trajectory` (J0–J6) |
| `gripper_controller` | `control_msgs/action/ParallelGripperCommand` on `/gripper_controller/gripper_cmd` (`finger_left_joint`, m per finger) |
| `joint_state_broadcaster` | `/joint_states` (9 moving joints) |

## Motion and hold test

Run with the simulation (or `rivet_description` mock launch) running:

```bash
ros2 run rivet_gazebo m1_motion_test.py                              # arm, gripper, hold (~5 min)
ros2 run rivet_gazebo m1_motion_test.py --only arm                   # or gripper / hold
ros2 run rivet_gazebo m1_motion_test.py --only hold --hold-seconds 10
```

| Part | Goals | Pass criterion |
|---|---|---|
| Arm | Zero pose; each joint alone to 50 % of its upper and lower limit and back (rail 0.64 m); combined poses `s7_variant`, `far_reach_horizontal`, `mixed_all_joints` | Controller success and steady-state error ≤ 0.5° / 1 mm |
| Gripper | 0 → 15 → 40 → 0 mm per finger | Error ≤ 1 mm and left − right ≤ 1 mm |
| Hold | Zero pose (gripper closed) and `far_reach_horizontal` (gripper 40 mm), 60 s each | Max drift < 1° / 2 mm; peak velocity and real-time factor are reported |

Errors are measured from `/joint_states` 1 s after each goal finishes. The script prints a summary and exits with 0 when every goal passes.

M1 result: 35/35 motion goals and 8/8 hold goals pass, drift 0.000, real-time factor ≈ 1.0 (WSL2, RTX 4050).

## Known limitations

- **Prismatic limit margin (Gazebo only).** A prismatic joint resting exactly on its limit locks under `gz_ros2_control` velocity commands in DART, and the rail and fingers start at their lower limit. With `sim_mode:=gz` the URDF widens their physics limits by 2 mm at each end (rail −0.002…1.282 m, fingers −0.002…0.042 m). Command only within the real limits (rail 0…1.28 m, fingers 0…0.040 m).
- **Mimic finger.** Gazebo logs `the chosen physics engine does not support mimic constraints`. This is harmless: `gz_ros2_control` drives `finger_right_joint` from `finger_left_joint` itself, and the test confirms symmetry.
- **S7 audit pose.** The M0 audit pose (J2 = 80°) reaches 95 mm below the bench top, so the test uses `s7_variant` with J2 = 60° (TCP about 87 mm above the bench).
- **Stiff position control.** `gz_ros2_control` turns position commands into a velocity servo limited by the URDF joint effort, so joints track almost exactly and do not sag unless the effort limit is exceeded.
- The world is a plain bench; the full workbench (pegboard, tool dock, objects, cameras) comes in M3.
