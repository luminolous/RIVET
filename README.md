# RIVET

**Robot for Instructed, Versatile Engineering-bench Tasks** — a simulated workbench assistant that follows English instructions.

RIVET is a 7-DOF arm with a three-finger hand, designed in Fusion 360 and simulated in MuJoCo. The goal is a robot that understands requests such as:

- *"Hand me the screwdriver."*
- *"Put all the screws in the left bin."*
- *"Tidy up the bench."*

A classical controller solves the tasks first and produces demonstrations. An image-based policy then learns from them. A separate reader turns each English sentence into a structured command for this policy. The project is simulation only, and the main policy is designed to train and run on a laptop GPU with 6 GB of memory.

![The robot fetches pliers, refuses to bring a hammer, sorts screws into the left bin and tidies the bench, each after a typed sentence](docs/images/instructions.gif)

*Four typed instructions, one after the other, shown at 4x speed. The learned policy moves the arm and sees the bench only through its two cameras. There is no hammer, so that sentence is refused; the typing mistake in "scews" is corrected. The scene was picked for its objects; how often the robot succeeds is measured [below](#english-instructions).*

## Results in short

| 100 new scenes per task | Learned policy, right command given | Learned policy, told by a sentence | Classical controller |
|---|---|---|---|
| Fetch one object | 99 | 98 | 100 |
| Sort 1 to 3 objects | 95 | 95 | 100 |
| Tidy everything | 72 | 79 | 100 |

Everything is simulation. The policy sees camera images, while the controller reads exact object poses. The sentences were written by another AI, not by human users. The columns come from different tests, each run once with everything fixed beforehand. What failed and which limits were missed: [docs/results.md](docs/results.md).

## Status

| # | Milestone | Status |
|---|---|---|
| M0 | Robot model | Done |
| M1 | Motion: IK, planning and smooth trajectories | Done |
| M2 | Grasping with the fingers | Done |
| M3 | Three tasks with the classical controller | Done |
| M4 | Environment and demonstration data | Done |
| M5 | Learned policy from images | Done |
| M6 | English instructions | Done, one of 12 limits missed |
| M7 | Evaluation, demo video and release | In progress: weights and video are not online yet |

Today the robot can fetch, sort and tidy ten kinds of bench objects, either with the classical controller or with a policy that sees them through two cameras. It takes typed English instructions: a separate reader turns each sentence into a structured command, and the policy itself does not read the sentence. Details: [docs/RIVET_roadmap.md](docs/RIVET_roadmap.md).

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

The classical controller takes a structured command and reads exact object poses from the simulator. It chooses the order of the objects and a free spot for each, and tries an object once more if a grasp fails.

| Fetch the screwdriver | Sort the screws into the left bin |
|---|---|
| ![The robot brings the screwdriver to the hand-over zone](docs/images/fetch.gif) | ![The robot puts two screws into the left bin and leaves the other objects alone](docs/images/sort.gif) |

Both clips run at real speed.

![The robot tidies ten objects from the bench into bins, a tool rack and a shelf](docs/images/tidy.gif)

*Tidying ten objects, shown at 8x speed. Each clip on this page shows one random scene, picked for the objects in it.*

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

The rules are the same as in the [task test](#tasks). The range shows which true success rates fit the result. For tidy it reaches below the goal, so another 100 scenes could miss it. In three later tests with new scenes, the same policy solved 89, 78 and 82 tidy scenes; over all four tests, it solved 321 of 400.

**What the policy knows.** While it runs, it gets only camera images, robot state and the command, never exact object poses; a unit test checks this. In training, the object poses recorded in the simulator were used as labels, to teach the two networks where the objects are in the images. The places on the bench, such as bins and shelf, are fixed and known. The classical controller has an advantage in this comparison, because it reads exact object poses.

| | |
|---|---|
| Size | 5.8 million parameters, plus 0.9 million for each camera network |
| Policy training | 48 minutes on a laptop RTX 4050, at most 352 MB of GPU memory |
| One step with both images | 18 ms in the median, at most 81 ms, on 4 CPU threads |
| Time per object, in scenes that both solved | 8.4 to 10.5 s, against 9.8 to 10.4 s for the classical controller |
| Joint jerk (99% quantile) | 191 to 209 rad/s³, against 72 to 75 rad/s³ for the classical controller |

Known limitations:

- **New objects.** The policy knows ten kinds of objects. Told the name of the most similar one, it placed a ball bearing in 48 of 50 scenes, but never found a marker pen or a sensor board (0 of 50 each). See [the results page](docs/results.md#new-objects).
- **Tidy.** The policy is told about one object at a time and does not know where the others are, so it cannot avoid them. Of the 28 failed scenes, 14 ended with an object tipped over or fallen, 6 with a collision, and 8 ran out of time.
- **Wrist limit.** The policy always turns the hand the short way, even when the wrist has no room left. The arm then jerks or stops, and sometimes the object slips out of the fingers. The wrist reached its limit in 29 of the 100 tidy scenes, and 17 of those were solved.
- **Screws.** All 5 failed sort scenes were with screws; 18 of 23 screw scenes were solved.
- **Only the end counts.** A scene is judged by where the objects end up. An object that is dropped and lands in its place would count as a success. This was seen once in earlier scenes, but in none of the solved test scenes.

The [training notebook](notebooks/training.ipynb) shows the dataset, the training curves, all results and scenes that went well or wrong.

## English instructions

The user types a sentence, and a small reader turns it into a command such as *sort, screw, left bin*. The policy gets only this command, the images and the robot state; **it does not read the sentence**. If the reader is unsure, or if the robot cannot do what is asked, the robot does not move.

The reader is a frozen sentence encoder (`all-MiniLM-L6-v2`) followed by five small networks, whose answers are averaged. Typing mistakes are corrected first. The policy is the one from the section above and was not trained again.

### Three tests

The reader was tested three times, each time with new sentences and 100 new scenes per task. The first two tests missed limits, so the reader was improved after each of them. **The third and last test passed 11 of 12 checks and missed one: the robot refused 35 of 40 sentences that it should refuse, and the limit was 36.** Each test ran once, with the reader, the code and the limits fixed beforehand, and no test sentence or scene was used for a second test.

| | Test 1 | Test 2 | Test 3 | Limit |
|---|---|---|---|---|
| Sentences written by another AI: commands read right | 38 of 40 | **79 of 100** | 100 of 100 | 95% |
| Sentences written by another AI: refused as they should be | **8 of 10** | 38 of 40 | **35 of 40** | 90% |
| Own sentences with new wordings, read right (mean of the tasks) | **84.5%** | 95.6% | 95.6% | 95% |
| Pairs that differ in one word, such as left and right: both right | **58 of 62** | **58 of 62** | 59 of 62 | 95% |
| Fetch solved, told by sentence / by label | 90 / 100 | **72** / 98 | 98 / 98 | 90 |
| Sort solved, told by sentence / by label | 94 / 94 | **78** / 94 | 95 / 95 | 80 |
| Tidy solved, told by sentence / by label | 88 / 89 | **72** / 78 | 79 / 82 | 70, and at most 5 below the label |
| Scenes with another command than meant, fetch / sort | 5 / 0 | **6** / 0 | 0 / 0 | 5 each |

Bold in the first three columns marks a missed limit. The other two checks, reading time and a known cause for every failure, passed in all three tests. The sentences differ from test to test, so the columns are not a fair comparison with each other.

**Who wrote the sentences.** Not a human user. The first set is by Gemini, the second by Claude Opus 5.5 and the third by ChatGPT; the last two got the same request, which also asked for a few typing mistakes. The training sentences and the "own" test sentences were written with the help of an AI coding agent, whose model is related to the author of the second set. How well the robot understands real users has not been tested.

**What went wrong in the third test.** Two sentences are clear mistakes: *"Fetch the wrench from the bench"* was read as the hex key, and *"Is the hex nut currently in the left bin?"* as an order. The other three are *"Can you hand me the screwdriver?"*, *"Could you sort all the PCBs into the right bin?"* and *"Are you able to tidy the workbench?"*. Their author meant them as questions that need no action, while the reader treats them as polite requests. The labels were left as they are, and all five count as mistakes.

**Is the encoder worth it?** A simple keyword matcher read the same corrected sentences in the third test. On the outside sentences it is close: 94 of 100 commands and 36 of 40 refusals. On the harder own sentences with new names and wordings, it reads 81% on average, against 95.6% for the reader.

Known limitations:

- **Names, not functions.** The reader knows objects by their names. Of 20 sentences such as *"something to pour my water into"*, it understood 3.
- **Similar objects.** Something that is not on the bench can be taken for something that is, such as a wrench for the hex key.
- **Some wordings.** *"Have you got the screwdriver for me?"* is usually refused.
- **One command at a time.** No conversation, no questions back, English only.
- **No way back.** The robot does not pick objects up again from the rack, the shelf or the bins, because its training data has no such moves.

## Quick start

Requires Python 3.11 or newer. Tested on Windows 11 with Python 3.12; other systems were not tried.

```bash
git clone https://github.com/luminolous/RIVET.git
cd RIVET
python -m venv .venv
.venv\Scripts\activate          # on Linux and macOS: source .venv/bin/activate
pip install -e ".[dev,plot]"
pytest
python scripts/demo_planning.py
```

The demo opens a window and moves the arm around a box on the bench. A warning about an empty attach prefix is harmless. Tests of the learned policy are skipped as long as PyTorch is not installed.

| Command | What it does |
|---|---|
| `python scripts/demo_tasks.py` | Fetches, sorts and tidies in one random scene each, in a window |
| `python scripts/demo_tasks.py --task tidy --objects all` | Tidies all ten objects, in a window |
| `python scripts/test_tasks.py` | Runs the task test above, without a window (6 to 17 minutes on 13 processes of a laptop) |
| `python scripts/test_replay.py` | Records 50 commands and replays their actions |
| `python scripts/record_dataset.py --split train --count 600` | Records the training data; can be stopped and continued |
| `python scripts/record_dataset.py --split validation --count 60` | Records the validation data |
| `python scripts/check_dataset.py` | Checks the dataset and measures how fast it can be read |
| `python scripts/demo_grasp.py` | Picks and places each training object once, in a window |
| `python scripts/test_grasping.py` | Runs the grasping test above, without a window |
| `python scripts/demo_line.py` | Lowers and raises the hand on straight lines |
| `python scripts/test_motion.py` | Runs the 200-target test above, without a window |
| `python scripts/map_reach.py` | Draws the reach map again |
| `python scripts/check_model.py` | Checks kinematics, mass, contacts and joint motion of the model |
| `python -m mujoco.viewer --mjcf=models/scenes/bench.xml` | Opens the bench scene |

### English instructions

```bash
pip install -e ".[plot,train,language]"
python scripts/download_weights.py
python scripts/demo_instruction.py
```

The second command gets the trained weights (33 MB) and the sentence encoder (91 MB) and checks them. The demo opens a window and asks for sentences in the terminal; `new` brings other objects and `quit` ends it. It runs on the CPU.

### Training

With downloaded weights, none of this is needed. The names below keep own results apart from them. Record the training and the validation data first. Then:

```bash
python scripts/train_finder.py --camera wrist_cam
python scripts/train_finder.py --camera overhead_cam
python scripts/find_objects.py --config policy_images
python scripts/train_policy.py --config policy_images --name my_policy
python scripts/evaluate_policy.py --run my_policy --config policy_images
python scripts/train_reader.py --name my_reader
```

The camera networks train on the CPU, about 50 minutes each, and the reader in 12 to 30 minutes. The policy trains on the GPU. On Windows, `pip` installs PyTorch without GPU support; get the other version first, as [pytorch.org](https://pytorch.org/get-started/locally/) describes, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

`scripts/demo_policy.py` records scenes and plays them in a window, solved or failed. `scripts/test_policy.py` and `scripts/test_instructions.py` are the final tests. They accept only the tested weights; `configs/` holds the three sets of outside sentences.

## Repository

| Path | Contents |
|---|---|
| `models/` | MuJoCo models: robot, objects and bench scenes |
| `assets/` | Meshes and CAD export |
| `src/rivet/` | Python package: simulation, control, planning, grasping, tasks, environment, data, policy and language |
| `configs/` | Motion, IK, planning, object, grasp, task, environment, dataset, policy and language settings, and the test sentences |
| `scripts/` | Checks, tests, training and demos |
| `notebooks/` | Training notebook, saved with its results |
| `tests/` | Unit tests |
| `docs/` | [Concept](docs/RIVET_concept.md), [roadmap](docs/RIVET_roadmap.md) and [results](docs/results.md) |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
