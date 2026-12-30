# RIVET

**Robot for Instructed, Versatile Engineering-bench Tasks** — a simulated workbench assistant that follows English instructions.

RIVET is a 7-DOF arm with a three-finger hand, designed in Fusion 360 and simulated in MuJoCo. The goal is a robot that understands requests such as:

- *"Hand me the screwdriver."*
- *"Put all the screws in the left bin."*
- *"Tidy up the bench."*

A classical controller solves the tasks first and produces demonstrations. An image-based policy then learns from them, guided by a structured command. The project is simulation only, and the main policy is designed to train and run on a laptop GPU with 6 GB of memory.

![The robot tidies ten objects from the bench into bins, a tool rack and a shelf](docs/images/tidy.gif)

*Tidying ten objects, shown at 8x speed. This is the classical controller, which reads exact object poses from the simulator. The learned policy works from camera images, see [below](#learned-policy).*

## Status

| # | Milestone | Status |
|---|---|---|
| M0 | Robot model | Done |
| M1 | Motion: IK, planning and smooth trajectories | Done |
| M2 | Grasping with the fingers | Done |
| M3 | Three tasks with the classical controller | Done |
| M4 | Environment and demonstration data | Done |
| M5 | Learned policy from images | Done |
| M6 | English instructions | In progress |
| M7 | Evaluation, demo video and release | |

Today the robot can fetch, sort and tidy ten kinds of bench objects, either with the classical controller or with a policy that sees them through two cameras. Commands are still structured labels, not English sentences. In the next milestone, a separate reader turns each sentence into such a command; the policy itself does not read the sentence. Details: [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md).

## Robot

| | |
|---|---|
| Arm | 7 revolute joints, upper arm 320 mm, forearm 300 mm |
| Hand | Three fingers on a triangular palm, two joints each, rubber pads down to the tip |
| Sensors | Wrist and overhead cameras, joint position, speed and torque, finger touch, wrist force and torque |
| Moving mass | 3.98 kg |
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

The hand reaches about 49% of the bench. Objects are placed inside the orange band, where every tested hand angle works.

## Grasping

The robot holds everything with its three fingers and confirms each grasp with the touch sensors. `scripts/test_grasping.py` picks one object from a random pose and places it at a random goal, 50 times per object:

| Object | Placed | Largest distance from the goal |
|---|---|---|
| Screwdriver | 50 of 50 | 1.9 mm |
| Pliers | 50 of 50 | 1.0 mm |
| Hex key | 50 of 50 | 0.8 mm |
| Screw | 50 of 50 | 0.9 mm |
| Nut | 50 of 50 | 2.8 mm |
| Circuit board on standoffs | 50 of 50 | 0.9 mm |
| Enclosure | 50 of 50 | 1.2 mm |
| Drinking glass | 50 of 50 | 5.2 mm |
| Glass vial | 50 of 50 | 2.4 mm |
| Coiled cable | 50 of 50 | 3.7 mm |

Three objects were held back and never used for tuning. Their grasps were set from their size before the first trial:

| Held-back object | Placed | Largest distance from the goal |
|---|---|---|
| Marker pen | 50 of 50 | 1.4 mm |
| Ball bearing | 50 of 50 | 3.2 mm |
| Sensor board on standoffs | 50 of 50 | 0.7 mm |

A trial counts only if nothing collides, the object ends within 20 mm of the goal and glass still stands. The goal for each training object was 90%. An earlier run with other random poses reached 499 of 500; in the failed trial, a straight move near the edge of the reach did not fit.

These are simulation results with one object on the bench. The controller reads exact object poses from the simulator, and objects are simplified, rigid shapes.

**Limit:** thin objects lying flat on the bench cannot be picked up, because the fingertips cannot get low enough beside them. Circuit boards therefore stand on 10 mm standoffs.

## Tasks

The controller takes a structured command, not yet an English sentence. It chooses the order of the objects and a free spot for each, and tries an object once more if a grasp fails.

| Fetch the screwdriver | Sort the screws into the left bin |
|---|---|
| ![The robot brings the screwdriver to the hand-over zone](docs/images/fetch.gif) | ![The robot puts two screws into the left bin and leaves the other objects alone](docs/images/sort.gif) |

Both clips run at real speed. Each clip on this page shows one random scene, picked for the objects in it.

`scripts/test_tasks.py` runs 50 random scenes per row:

| Task | Objects on the bench | Scenes solved | Mean time |
|---|---|---|---|
| Fetch one object | 3 to 5 | 50 of 50 | 10 s |
| Sort 1 to 3 objects | 3 to 5 | 50 of 50 | 16 s |
| Tidy everything | 3 to 5 | 50 of 50 | 43 s |
| Tidy everything | 10 | 50 of 50 | 103 s |

A scene counts only if every named object ends in its place, no other object moves more than 5 mm, the robot touches nothing but the object it is moving, and joint speeds stay within the design limits. The result is judged from the final object poses, not from the controller's own report. The goal was 90%.

This run had no failures, but the controller is not perfect: earlier runs with ten objects solved 99 of 100 scenes twice. In both failed scenes, it found no collision-free way to carry the pliers.

## Demonstration data

The policy sees the bench through `BenchEnv`, a `gymnasium` environment. It gets a wrist image (128 × 128 px), an overhead image (192 × 128 px) and robot state, and returns a hand pose and finger targets ten times per second. Exact object poses are not part of what it sees.

`scripts/record_dataset.py` lets the classical controller solve a scene, replays its actions through the environment without feedback, and keeps what the cameras and sensors showed during the replay. Only commands whose replay succeeds are stored.

| Part | Commands kept | Single-object moves | Size |
|---|---|---|---|
| Training | 599 of 600 | 1011 | 1.7 GB |
| Validation | 60 of 60 | 95 | 0.2 GB |
| Test | 60 of 60 | 92 | 0.2 GB |

The discarded command was one the controller could not solve. The three parts use separate seeds. The dataset is not in the repository; recording it again takes about 35 minutes on 10 processes.

## Learned policy

The policy learned all three tasks from the demonstrations above. Two small networks, one per camera, find the objects in the images. A transformer reads what they found, the robot state, the command and the free spot for the object, and predicts the next 1.6 seconds of motion.

The final test compares the policy with the classical controller in the same 100 new scenes per task, with 3 to 5 objects on the bench. It ran once, with the policy, the code and the rules fixed beforehand:

| Task | Policy | Goal | 95% range | Classical controller |
|---|---|---|---|---|
| Fetch one object | **99 of 100** | 90 | 95 to 100% | 100 of 100 |
| Sort 1 to 3 objects | **95 of 100** | 80 | 89 to 98% | 100 of 100 |
| Tidy everything | **72 of 100** | 70 | 63 to 80% | 100 of 100 |

The rules are the same as in the [task test](#tasks). The range shows which true success rates fit the result. For tidy it reaches below the goal, so another 100 scenes could miss it.

**What the policy knows.** While it runs, it gets only camera images, robot state and the command, never exact object poses; a unit test checks this. In training, the object poses recorded in the simulator were used as labels, to teach the two networks where the objects are in the images. The places on the bench, such as bins and shelf, are fixed and known. The classical controller has an advantage in this comparison, because it reads exact object poses.

| | |
|---|---|
| Size | 5.8 million parameters, plus 0.9 million for each camera network |
| Policy training | 48 minutes on a laptop RTX 4050, at most 352 MB of GPU memory |
| One step with both images | 18 ms in the median, at most 81 ms, on 4 CPU threads |
| Joint jerk (99% quantile) | 191 to 209 rad/s³, against 72 to 75 rad/s³ for the classical controller |

Known limitations:

- **Tidy.** The policy is told about one object at a time and does not know where the others are, so it cannot avoid them. Of the 28 failed scenes, 14 ended with an object tipped over or fallen, 6 with a collision, and 8 ran out of time.
- **Wrist limit.** The policy always turns the hand the short way, even when the wrist has no room left. The arm then jerks or stops, and sometimes the object slips out of the fingers. The wrist reached its limit in 29 of the 100 tidy scenes, and 17 of those were solved.
- **Screws.** All 5 failed sort scenes were with screws; 18 of 23 screw scenes were solved.
- **Only the end counts.** A scene is judged by where the objects end up. An object that is dropped and lands in its place would count as a success. This was seen once in earlier scenes, but in none of the solved test scenes.

The [training notebook](notebooks/training.ipynb) shows the dataset, the training curves, all results and scenes that went well or wrong.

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
| `python scripts/demo_tasks.py` | Fetches, sorts and tidies in one random scene each, in a window |
| `python scripts/demo_tasks.py --task tidy --objects all` | Tidies all ten objects, in a window |
| `python scripts/test_tasks.py` | Runs the task test above, without a window (about 6 minutes on 13 processes) |
| `python scripts/test_replay.py` | Records 50 commands and replays their actions |
| `python scripts/record_dataset.py --split train --count 600` | Records the training data; can be stopped and continued |
| `python scripts/check_dataset.py` | Checks the dataset and measures how fast it can be read |
| `python scripts/demo_grasp.py` | Picks and places each training object once, in a window |
| `python scripts/test_grasping.py` | Runs the grasping test above, without a window |
| `python scripts/demo_line.py` | Lowers and raises the hand on straight lines |
| `python scripts/test_motion.py` | Runs the 200-target test above, without a window |
| `python scripts/map_reach.py` | Draws the reach map again |
| `python scripts/check_model.py` | Checks kinematics, mass, contacts and joint motion of the model |
| `python -m mujoco.viewer --mjcf=models/scenes/bench.xml` | Opens the bench scene |

To train and test the policy, record the training and validation data first. Then:

```bash
pip install -e ".[plot,train]"
python scripts/train_finder.py --camera wrist_cam
python scripts/train_finder.py --camera overhead_cam
python scripts/find_objects.py --config policy_images
python scripts/train_policy.py --config policy_images --name all_images
python scripts/evaluate_policy.py --run all_images --config policy_images
```

The camera networks train on the CPU, about 50 minutes each; the policy trains on the GPU. The trained weights are not in the repository. `scripts/demo_policy.py` records scenes and plays them in a window, solved or failed. `scripts/test_policy.py` is the final test above; it accepts only the tested weights.

## Repository

| Path | Contents |
|---|---|
| `models/` | MuJoCo models: robot, objects and bench scenes |
| `assets/` | Meshes and CAD export |
| `src/rivet/` | Python package: simulation, control, planning, grasping, tasks, environment, data and policy |
| `configs/` | Motion, IK, planning, object, grasp, task, environment, dataset and policy settings |
| `scripts/` | Checks, tests, training and demos |
| `notebooks/` | Training notebook, saved with its results |
| `tests/` | Unit tests |
| `docs/` | [Concept](docs/RIVET_concept.md) and [roadmap](docs/RIVET_roadmap.md) |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
