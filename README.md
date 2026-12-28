# RIVET

**Robot for Instructed, Versatile Engineering-bench Tasks** — a simulated workbench assistant that follows English instructions.

RIVET is a 7-DOF arm with a three-finger hand, designed in Fusion 360 and simulated in MuJoCo. The goal is a robot that understands requests such as:

- *"Hand me the screwdriver."*
- *"Put all the screws in the left bin."*
- *"Tidy up the bench."*

A classical controller solves the tasks first and produces demonstrations. An image-based policy then learns from them, guided by the instruction. The project is simulation only, and the main policy is designed to train and run on a laptop GPU with 6 GB of memory.

## Status

| # | Milestone | Status |
|---|---|---|
| M0 | Robot model | Done |
| M1 | Motion: IK, planning and smooth trajectories | Next |
| M2 | Grasping: fingers, suction and magnet | |
| M3 | Three tasks with the classical controller | |
| M4 | Environment and demonstration data | |
| M5 | Learned policy from images | |
| M6 | English instructions | |
| M7 | Evaluation, demo video and release | |

Only the robot model exists today; the tasks and the policy are planned. Details: [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md).

## Robot

| | |
|---|---|
| Arm | 7 revolute joints, upper arm 320 mm, forearm 300 mm |
| Hand | Three fingers on a triangular palm, two joints each, rubber pads |
| Tools | Suction cup and magnet, held by the fingers |
| Sensors | Wrist and overhead cameras, joint position, speed and torque, finger touch, wrist force and torque |
| Moving mass | 3.99 kg |
| Rated payload | 0.5 kg (design value) |

Actuator values are estimates; no real motors have been selected.

## Quick start

Requires Python 3.10 or newer.

```bash
pip install mujoco numpy
python scripts/check_model.py
python -m mujoco.viewer --mjcf=models/scenes/bench.xml
```

The second command checks kinematics, mass, contacts, joint motion and hold drift. The third opens the bench scene. A warning about an empty attach prefix is harmless.

## Repository

| Path | Contents |
|---|---|
| `models/` | MuJoCo models: robot, tools and bench scene |
| `assets/` | Meshes, CAD export and tool data |
| `scripts/` | Model checks |
| `docs/` | [Concept](docs/RIVET_concept.md) and [roadmap](docs/RIVET_roadmap.md) |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
