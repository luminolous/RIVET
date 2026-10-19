# rivet_gazebo

Gazebo Harmonic simulation for **RIVET**: worlds, launch files and the ros_gz bridge configuration. Work in progress (milestone M1).

## Contents

| Path | What |
|---|---|
| `worlds/rivet_bench_m1.sdf` | M1 world: ground, sun, static bench 1.60 × 0.70 m with the top at z = 0.9 m. Physics step 1 ms |

Bench placement in `world`: x −0.10…1.50 m, y −0.05…0.65 m. The rail runs along the back edge with its left end at the origin, so the robot is spawned with `mount_xyz:="0 0 0.9"`.

## Open the world on its own

```bash
colcon build --symlink-install --packages-select rivet_gazebo
source install/setup.bash
gz sim -r install/rivet_gazebo/share/rivet_gazebo/worlds/rivet_bench_m1.sdf
```

Spawning the robot and ros2_control are added in the next M1 steps.
