<h1 align="center">RIVET</h1>

<p align="center"><b>Robot for Instructed, Versatile Engineering-bench Tasks</b></p>

<p align="center">
  A simulated robot arm reads a typed English sentence, looks at a workbench through two cameras,
  and fetches, sorts or tidies what lies there. It learned the motion from a classical controller.
  We test it in 300 new scenes with sentences it has never seen.
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="MuJoCo 4.2" src="https://img.shields.io/badge/MuJoCo-4.2-7C4DFF">
  <img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="pytest 554 passed" src="https://img.shields.io/badge/pytest-554%20passed-4C9A2A?logo=pytest&logoColor=white">
  <a href="https://huggingface.co/lumicero/collections"><img alt="Models and data on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-models%20and%20data-FFD21E?logo=huggingface&logoColor=white"></a>
  <a href="LICENSE"><img alt="License Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-555555"></a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#english-instructions">English instructions</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/luminolous/RIVET/issues">Report an issue</a>
</p>

---

<p align="center">
  <img width="100%" alt="The robot hands over pliers, sorts nuts into the right bin and tidies the bench after typed sentences, then refuses to pour a liquid" src="docs/images/banner.gif">
</p>

<p align="center"><sub>Four sentences from our last test, with the images the policy gets on the right. We picked these scenes. The card at the lower right shows the playback speed.</sub></p>

The full demo takes 78 seconds and includes a scene that fails.

https://github.com/user-attachments/assets/da75de51-d5c0-4388-a1a1-6f4f0284c689

RIVET is a 7-joint arm with a three-finger hand on a fixed base. You type *"Put all the screws in the left bin"*, and a small reader turns the sentence into a command. A learned policy then moves the arm, ten decisions per second, from two camera images and the state of its own joints. If you ask for something the robot cannot do, it stays still and tells you so.

We designed the robot in Fusion 360 and built the project on a laptop with a 6 GB GPU. Everything here is simulation. Nobody has tried it on real hardware.

## How it works

```mermaid
flowchart LR
    S["Typed sentence"] --> R["Reader<br/>frozen MiniLM + 5 small networks"]
    R -->|"sort · screw · left bin"| P["Policy<br/>transformer, 5.8 M parameters"]
    R -->|unclear or impossible| N["Refuse"]
    W["Wrist camera"] --> F["Two finder networks"]
    O["Overhead camera"] --> F
    F -->|where the object is| P
    J["Joint state and touch"] --> P
    P -->|next 1.6 s of motion| A["Arm and hand"]
```

A classical controller came first. It reads exact object poses from the simulator, plans collision-free paths and closes the fingers until the touch sensors confirm a grasp. We let it solve 600 commands, replayed its actions while the cameras recorded, and kept each replay that ended in success. That gave us 1,011 single-object moves to learn from.

The policy has to work without those exact poses. Two small networks, one per camera, find the named object in the images. A transformer takes that position, the joint state and the command, and predicts the next 1.6 seconds of motion. During training we used the recorded object poses as labels for the two finder networks. The running policy never receives them, and a unit test checks this.

Language stays separate from motion. The reader produces a command such as *sort, screw, left bin*, and the policy sees that command alone. When a run fails, you can tell whether the robot misread you or mishandled the object. The [design page](docs/design.md) covers the arm, the hand, the bench and the models in more detail.

## Results

| Scenes solved, out of 100 | Policy, given the right command | Policy, given a sentence | Classical controller |
|---|---|---|---|
| Fetch one object | 99 | 98 | 100 |
| Sort 1 to 3 objects | 95 | 95 | 100 |
| Tidy everything | 72 | 79 | 100 |

We ran each test once, in scenes with 3 to 5 objects, after we had committed the code, the weights and the goals. A scene counts when each named object ends in its place, the robot touches nothing else, nothing tips over and the joints stay within their speed limits. The goals for the first column were 90, 80 and 70.

The controller has an unfair advantage, since it knows where each object is. Measured per object, the policy keeps up with it: 8.4 to 10.5 s, against 9.8 to 10.4 s. Its motion is rougher. The 99% quantile of the joint jerk lies near 200 rad/s³, 2.5 to 2.9 times that of the controller. One decision takes 18 ms on a laptop CPU, and training took 48 minutes on the GPU.

Tidying is the weak spot. We repeated it in three later tests with the same weights, and over all four the policy solved 321 of 400 scenes. It hears about one object at a time and does not know where the others stand, so it knocks some of them over. The [results page](docs/results.md) lists each cause of failure with pictures.

<p align="center">
  <img width="100%" alt="Four moments of a sort scene: the hand loses a screw in front of the right bin" src="docs/images/failure_tipped.jpg">
</p>

<p align="center"><sub>The first sort scene that failed in the policy test. The screw slips out of the fingers in front of the bin.</sub></p>

## English instructions

The reader combines a frozen sentence encoder, `all-MiniLM-L6-v2`, with five small networks that read the task, the object and the bin, and averages their answers. It corrects typing mistakes first and refuses a sentence when it is unsure.

We tested it three times. The first two tests missed several limits, so we improved the reader after each and wrote new sentences for the next one. The third and last test passed 11 of 12 checks. The one it missed: the robot refused 35 of 40 sentences that it should refuse, and we had set the limit at 36. A bold number marks a missed limit.

| | Test 1 | Test 2 | Test 3 | Limit |
|---|---|---|---|---|
| Commands by another AI, read right | 38 of 40 | **79 of 100** | 100 of 100 | 95% |
| Sentences by another AI to refuse, refused | **8 of 10** | 38 of 40 | **35 of 40** | 90% |
| Own new wordings, read right | **84.5%** | 95.6% | 95.6% | 95% |
| Pairs that differ in one word, both right | **58 of 62** | **58 of 62** | 59 of 62 | 95% |
| Fetch solved, by sentence / by label | 90 / 100 | **72 / 98** | 98 / 98 | 90 |
| Sort solved, by sentence / by label | 94 / 94 | **78 / 94** | 95 / 95 | 80 |
| Tidy solved, by sentence / by label | 88 / 89 | **72 / 78** | 79 / 82 | 70, at most 5 below the label |
| Wrong command carried out, fetch / sort | 5 / 0 | **6 / 0** | 0 / 0 | 5 each |

No human user wrote the test sentences. Gemini wrote the first set, Claude Opus 5.5 the second and ChatGPT the third. An AI coding agent, related to the author of the second set, helped us write the training sentences and the "own" wordings. We have not measured how well the robot understands real people.

A matcher that looks for fixed words does almost as well on the sentences by ChatGPT: it read 94 of 100. On our own new wordings it drops to 81%, where the reader holds 95.6%.

## Limitations

The policy knows ten kinds of objects. We also gave it three it had never seen and told it the name of the closest match. It placed the ball bearing in 48 of 50 scenes and never found the marker pen or the sensor board.

Its wrist turns the short way, even when the joint has no room left. In 29 of the 100 tidy scenes of the policy test the wrist reached its limit, and 12 of those scenes failed. The robot also cannot take an object back out of a bin, off the shelf or from the tool rack, because the recordings contain no such move.

The reader knows objects by name. Ask for *"something to pour my water into"* and it will refuse or guess: it understood 3 of 20 such sentences. In one test sentence it took a wrench for the hex key. It handles one command at a time, in English, without follow-up questions.

The objects are simplified rigid shapes, the light never changes, and the joint sensors are ideal. Thin parts that lie flat on the bench are out of reach for the fingertips, so the circuit boards stand on 10 mm standoffs.

## Quick start

You need Python 3.11 or newer. We tested the steps below on Windows 11 with Python 3.12 and have not tried other systems.

```bash
git clone https://github.com/luminolous/RIVET.git
cd RIVET
python -m venv .venv
.venv\Scripts\activate          # on Linux and macOS: source .venv/bin/activate
pip install -e ".[dev,plot]"
pytest
python scripts/demo_tasks.py
```

The last command opens a window in which the classical controller fetches, sorts and tidies. MuJoCo warns about an empty attach prefix; you can ignore that. Without PyTorch, pytest skips the tests of the learned policy.

### Talk to the robot

```bash
pip install -e ".[plot,train,language]"
python scripts/download_weights.py
python scripts/demo_instruction.py
```

The second command fetches the weights (33 MB) and the sentence encoder (91 MB) and verifies their checksums. **We have not published the weights yet, so this step stops with a message for now.** In the demo you type sentences into the terminal and watch the robot in a window. Type `new` for other objects and `quit` to leave. A CPU is enough.

### Train it yourself

Record the demonstrations first. That takes about 35 minutes on 10 processes and 1.8 GB of disk space.

```bash
python scripts/record_dataset.py --split train --count 600
python scripts/record_dataset.py --split validation --count 60
python scripts/train_finder.py --camera wrist_cam
python scripts/train_finder.py --camera overhead_cam
python scripts/find_objects.py --config policy_images
python scripts/train_policy.py --config policy_images --name my_policy
python scripts/evaluate_policy.py --run my_policy --config policy_images
python scripts/train_reader.py --name my_reader
```

Each finder needs about 50 minutes on the CPU and the reader 12 to 30. Train the policy on a GPU. On Windows, `pip` installs PyTorch without GPU support, so get the right version from [pytorch.org](https://pytorch.org/get-started/locally/) first, for example with `pip install torch --index-url https://download.pytorch.org/whl/cu130`.

### Check our numbers

`scripts/test_motion.py`, `scripts/test_grasping.py` and `scripts/test_tasks.py` repeat the tests of the classical controller without a window. `scripts/test_policy.py` and `scripts/test_instructions.py` are the final tests of the policy and the reader, and they accept the tested weights alone. The [training notebook](notebooks/training.ipynb) shows the dataset, the loss curves and example scenes.

The code of the robot is in `src/rivet/`, the MuJoCo models are in `models/`, and the settings of each part, with all test sentences, are in `configs/`.

## License

RIVET uses the [Apache License 2.0](LICENSE).
