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
| M1 | Motion: IK, planning and smooth trajectories | Done |
| M2 | Grasping: fingers, suction and magnet | Next |
| M3 | Three tasks with the classical controller | |
| M4 | Environment and demonstration data | |
| M5 | Learned policy from images | |
| M6 | English instructions | |
| M7 | Evaluation, demo video and release | |

Today the arm can move its hand to targets on the bench. It cannot grasp yet; the tasks and the policy are planned. Details: [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md).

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

## Motion

The arm plans a collision-free move to a point 10 cm above the target, then lowers the hand on a straight line. `scripts/test_motion.py` measures this on an empty bench, starting from the same ready pose each time:

| 200 random targets, hand pointing straight down | Result | Goal |
|---|---|---|
| Reached without collision | 200 of 200 | 95% |
| Largest final hand error | 0.010 mm, 0.003° | 2 mm, 1° |
| Largest distance from the straight line | 0.28 mm | 2 mm |
| Highest joint speed | 91% of the design limit | 100% |

These are simulation results with ideal joint sensors, not what real hardware would reach. In a separate test, the arm also completed 200 of 200 moves on a bench with a box in the way.

![Map of the bench: the hand reaches a ring-shaped area around the robot base](docs/images/reach_map.png)

The hand reaches about 49% of the bench. Objects will be placed inside the orange band, where every tested hand angle works.

## Quick start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev,plot]"
pytest
python scripts/demo_planning.py
```

The demo opens a window and moves the arm around a box on the bench. A warning about an empty attach prefix is harmless.

| Command | What it does |
|---|---|
| `python scripts/demo_line.py` | Lowers and raises the hand on straight lines |
| `python scripts/test_motion.py` | Runs the 200-target test above, without a window |
| `python scripts/map_reach.py` | Draws the reach map again |
| `python scripts/check_model.py` | Checks kinematics, mass, contacts and joint motion of the model |
| `python -m mujoco.viewer --mjcf=models/scenes/bench.xml` | Opens the bench scene with both tools |

## Repository

| Path | Contents |
|---|---|
| `models/` | MuJoCo models: robot, tools and bench scene |
| `assets/` | Meshes, CAD export and tool data |
| `src/rivet/` | Python package: simulation, control and planning |
| `configs/` | Motion, IK and planning settings |
| `scripts/` | Checks, tests and demos |
| `tests/` | Unit tests |
| `docs/` | [Concept](docs/RIVET_concept.md) and [roadmap](docs/RIVET_roadmap.md) |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
