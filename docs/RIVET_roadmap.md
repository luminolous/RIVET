# RIVET — Roadmap

| # | Milestone | Status |
|---|---|---|
| M0 | Robot model: CAD, MJCF and model checks | Done (2026-12-28) |
| M1 | Motion: IK, planning and smooth trajectories | Done (2026-12-29) |
| M2 | Grasping with the fingers | Done (2026-12-29) |
| M3 | Three tasks with the classical controller | Done (2026-12-29) |
| M4 | Environment and demonstration data | Done (2026-12-29) |
| M5 | Learned policy from images | Done (2026-12-31) |
| M6 | English instructions | Done (2027-01-01), one limit missed |
| M7 | Evaluation, demo video and release | In progress: weights and video are not online yet |
| M8 | Extensions (optional) | |

Each milestone ends in something that can be shown. M0–M3 already form a complete demo without learning. M4–M6 add the AI part. M7 makes it portfolio-ready.

## Details

### M0 — Robot model

Done when the model matches the CAD design and holds still in simulation.

- Fusion 360 design: `RIVET_robot`.
- `models/rivet.xml`, `models/scenes/bench.xml`.
- `scripts/check_model.py`: 32 of 32 checks passed on MuJoCo 4.2.0, on Linux and on Windows.

### M1 — Motion

- Reach a bench target from any start pose without collisions.
- Smooth trajectories within speed and acceleration limits.
- Reachability map of the bench.

Done when random targets in the placement band are reached reliably and the motion has no visible jerk.

Result: `scripts/test_motion.py` reached 200 of 200 random targets from the `ready` pose without collision on the empty bench. The final hand error was at most 0.010 mm and 0.003°, and joint speed stayed below 91% of the design limits. Another 200 of 200 moves between random poses succeeded with a box on the bench. The largest joint jerk in the acceptance test, 199.6 rad/s³, is the smoothness baseline for M5. The map is in `docs/images/reach_map.png`.

### M2 — Grasping

- Object set with training objects and held-back objects.
- Grasp presets for the fingers.
- Slim fingertips with rubber down to the tip, for low objects.
- Pick and place with touch feedback.

Done when every training object can be picked and placed with its usual grasp.

Result: `scripts/test_grasping.py` placed 500 of 500 objects within 5.2 mm of the goal, 50 trials for each of the ten training objects, without a collision. Three held-back objects, never used for tuning, reached 150 of 150. One object was on the bench at a time.

Limit: thin objects lying flat on the bench cannot be picked up. RIVET has no suction or magnet tool.

### M3 — Three tasks

- Bench scene with tool rack, bins and hand-over zone.
- Fetch, sort and tidy with the classical controller.
- Random starts and automatic success checks.

Done when all three tasks run end to end. **First public demo.**

Result: `scripts/test_tasks.py` solved 50 of 50 random scenes each for fetch, sort and tidy with 3 to 5 objects, and 50 of 50 for tidy with all ten training objects. Nothing collided and no move had to be repeated. Two earlier runs of 100 tidy scenes with ten objects solved 99 each; the pliers found no collision-free way.

### M4 — Environment and data

- `gymnasium` environment with images, robot state and success signal.
- Automatic recording of demonstrations.
- Compressed dataset with separate training, validation and test seeds.

Done when a recorded demonstration replays correctly and the dataset loads fast enough for training.

Result: `scripts/test_replay.py` replayed 50 of 50 recorded commands from their actions alone. The dataset holds 1011 training, 95 validation and 92 test moves from separate seeds; 1 of 720 commands was discarded. Eight reader processes deliver about 4700 samples per second, so one pass over the training data takes about 20 seconds of reading.

### M5 — Learned policy

- One task from state, then one task from images, then all three.
- Action chunks, blending and interpolation for smooth motion.

Done when the image policy completes all three tasks on known objects within the 6 GB GPU limit.

Result: `scripts/test_policy.py` ran once on 100 new scenes per task with 3 to 5 objects. The policy solved 99 for fetch, 95 for sort and 72 for tidy; the goals were 90, 80 and 70. The classical controller, which reads exact object poses, solved all 300. Training took 48 minutes and at most 352 MB of GPU memory. One policy step takes 18 ms in the median and at most 81 ms on the CPU. The motion is rougher than that of the controller: the 99% quantile of the joint jerk is 191 to 209 rad/s³ against 72 to 75 rad/s³. `notebooks/training.ipynb` shows the details.

Recorded object poses were used as labels in training. The running policy never gets them.

Limits: the policy is told about one object at a time, so it cannot avoid the others while tidying. It also turns the hand the short way when the wrist is at its limit, and then jerks or stops.

### M6 — Language

- Instruction templates and paraphrases.
- Frozen English sentence encoder and a small reader that turns a sentence into a structured command. The policy gets the command, not the sentence.
- Unclear sentences are refused.
- Contrast tests such as "left bin" against "right bin".

Done when the robot picks the right object and bin for new phrasings. **Second public demo.**

Result: the reader was tested three times with new sentences and 100 new scenes per task, and improved after the first and the second test. The third and last test passed 11 of 12 checks. All 100 commands written by another AI were read right, and the robot solved 98 fetch, 95 sort and 79 tidy scenes, against 98, 95 and 82 with the command as a label. Missed: 35 of 40 sentences were refused that should be, and the limit was 36. The README lists all three tests.

The outside sentences were written by other AIs (Gemini, Claude and ChatGPT), not by human users. The policy was not trained again and does not read the sentence.

Limits: objects are known by name and hardly by function, and an object that is not on the bench is sometimes taken for a similar one.

### M7 — Evaluation and release

- Comparison with the classical controller on known objects, new objects and new phrasings.
- Results table, failure analysis, demo video and final README.

Done when all results are on one page, the quick start works in an empty environment, and the weights and the video are online.

Result so far: [results.md](results.md) is written by a script from the saved test results and names every missed limit. For three new objects, the policy was told the name of the most similar known one, 50 scenes each. It placed the ball bearing 48 times and never found the marker pen or the sensor board; the classical controller placed all 150. Every command of the quick start that needs no window was tried in an empty environment on Windows, long trainings only for a few steps. The demo video is rendered from recorded test scenes.

Limit: the policy knows ten kinds of objects, and a new one is found only if it looks much like a known one.

### M8 — Extensions (optional)

- Finding objects that the policy never learned, for example with a general image network.
- Telling the policy where the other objects are, so that it can avoid them.
- Reinforcement learning for more robust grasps.
- A policy that learns from the sentence itself.
- A wider turning range of the last wrist joint (±270°), with a new dataset and a new training.
- Picking objects up again from the tool rack, the shelf and the bins. The dataset has no such moves, so this also needs a new dataset and a new training.
- Fine-tuning a small vision-language-action model on a cloud GPU.
- Holding a workpiece, or inspecting a part with the wrist camera.
