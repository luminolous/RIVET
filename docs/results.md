# RIVET — Results

All results of the project on one page, including the limits that were missed. Everything is simulation; nothing was tried on real hardware.

`scripts/make_results.py` writes this page from `docs/results.template.md` and the saved test results. The numbers in the tables are not typed by hand.

## In short

- **The classical controller**, which reads exact object poses from the simulator, solved every scene of its tests.
- **The learned policy**, which sees only camera images, met all goals of its test. Fetching and sorting work almost always. Tidying fails in about one scene of five.
- **English instructions** passed 11 of 12 checks in the third and last test. Two earlier tests missed more.
- **New objects** are mostly beyond the policy: it could handle one of three.

## How the tests were done

- The policy, the code, the scenes and the limits were fixed and committed before each test of the policy and the instructions, and each test ran once. Afterwards, its scenes and sentences were not used for another test.
- A scene counts as solved only if every named object ends in its place, no other object moves, nothing collides, nothing tips over, and joint speeds stay within the limits. This is judged from the final object poses and all contacts, not from what the robot reports.
- The 95% range shows which true success rates fit a result (Wilson interval).
- The objects are simplified, rigid shapes, and the joint sensors are ideal.

## Classical controller

| Motion on an empty bench | Result | Goal |
| --- | --- | --- |
| Targets reached without collision | 200 of 200 | 95% |
| Largest final hand error | 0.010 mm, 0.003° | 2 mm, 1° |
| Largest distance from the straight line | 0.28 mm | 2 mm |
| Highest joint speed, share of the design limit | 91% | 100% |

| Object | Placed | Largest distance from the goal (mm) |
| --- | --- | --- |
| Screwdriver | 50 of 50 | 1.9 |
| Pliers | 50 of 50 | 1.0 |
| Hex key | 50 of 50 | 0.8 |
| Screw | 50 of 50 | 0.9 |
| Nut | 50 of 50 | 2.8 |
| Circuit board | 50 of 50 | 0.9 |
| Enclosure | 50 of 50 | 1.2 |
| Drinking glass | 50 of 50 | 5.2 |
| Glass vial | 50 of 50 | 2.4 |
| Cable | 50 of 50 | 3.7 |
| Marker pen, held back | 50 of 50 | 1.4 |
| Bearing, held back | 50 of 50 | 3.2 |
| Sensor board, held back | 50 of 50 | 0.7 |

One object was on the bench at a time, 50 random trials each. The held-back objects were never used for tuning.

| Task | Scenes solved | Mean time |
| --- | --- | --- |
| Fetch | 50 of 50 | 10 s |
| Sort | 50 of 50 | 16 s |
| Tidy | 50 of 50 | 43 s |
| Tidy, all objects | 50 of 50 | 103 s |

There were 3 to 5 objects on the bench, or all ten in the last row. Two earlier runs with all ten objects solved 99 of 100 scenes each; in the failed ones, no collision-free way to carry the pliers was found.

## Learned policy

The policy and the classical controller started from the same 100 new scenes per task:

| Task | Policy | Goal | 95% range | Controller | Time per object | Joint jerk (rad/s³) |
| --- | --- | --- | --- | --- | --- | --- |
| Fetch | **99 of 100** | 90% | 95 to 100% | 100 of 100 | 8.4 / 9.8 s | 192 / 74 |
| Sort | **95 of 100** | 80% | 89 to 98% | 100 of 100 | 10.0 / 10.4 s | 191 / 75 |
| Tidy | **72 of 100** | 70% | 63 to 80% | 100 of 100 | 10.5 / 10.3 s | 209 / 72 |

Time and jerk are given as policy / controller. The time per object counts only scenes that both solved. The comparison is not even: the controller knows exact object poses, and the policy has to find the objects in the images. In training, recorded object poses were used as labels for the two networks that find them; they are never an input of the policy. One policy step takes 18 ms in the median and at most 81 ms on the CPU.

### The same policy in four tests

The policy never changed after its test. In the three language tests, it ran again in new scenes with the right command as a label, which gives four results for the same policy:

![Solved scenes of the policy in four tests with 95% ranges: fetch 98 to 100, sort 94 to 95, tidy 72 to 89](images/success.png)

| Task | Policy test | Language test 1 | Language test 2 | Language test 3 | Together | 95% range |
| --- | --- | --- | --- | --- | --- | --- |
| Fetch | 99 | 100 | 98 | 98 | **395 of 400** | 97 to 99% |
| Sort | 95 | 94 | 94 | 95 | **378 of 400** | 92 to 96% |
| Tidy | 72 | 89 | 78 | 82 | **321 of 400** | 76 to 84% |

One test of 100 scenes is a rough measure, above all for tidying. All four tests together are the best estimate.

### Why scenes fail

| Cause, 400 scenes per task | Fetch | Sort | Tidy |
| --- | --- | --- | --- |
| Tipped over or fell | 1 | 8 | 31 |
| Collision | 1 | 10 | 22 |
| Not placed | 2 | 2 | 14 |
| Not picked up | 1 | 2 | 12 |
| **All failures** | **5** | **22** | **79** |

*Not picked up* and *not placed* are scenes that ran out of time.

One rule is stricter than it should be. A scene ends as "fell" when an object is more than 5 mm below the bench top, and an object that is dropped can sink in that far for a moment when it lands. In a look at the recordings afterwards, this had ended 4 of these 1200 scenes although the object was still on the bench. They stay counted as failures, and whether the policy would have solved them is not known.

Each picture below shows the first scene in its test that failed in this way. None was picked by hand.

**Collision.** The circuit board touches the glass while it is carried past. All objects end in their places, but the scene counts as failed. The policy is told about one object at a time and does not know where the others are.

![Four moments of a tidy scene: the hand carries a circuit board and brushes the drinking glass](images/failure_collision.jpg)

**Tipped over.** The screw slips out of the fingers on the way to the right bin, lands in front of it and lies at an angle.

![Four moments of a sort scene: the hand loses a screw in front of the right bin](images/failure_tipped.jpg)

**Out of time.** The screwdriver is brought to the tool rack at 50 s, but ends partly outside. The policy does not come back to correct this and waits until the time is over.

![Four moments of a tidy scene: the screwdriver lies across the edge of the tool rack, and the arm stands still](images/failure_timeout.jpg)

## English instructions

A small reader turns each sentence into a structured command. The policy gets the command and does not read the sentence. The reader was tested three times and improved after the first and the second test. **Bold** marks a missed limit:

|  | Test 1 (Gemini) | Test 2 (Claude Opus 5.5) | Test 3 (ChatGPT) | Limit |
| --- | --- | --- | --- | --- |
| Sentences by another AI: commands read right | 38 of 40 | **79 of 100** | 100 of 100 | 95% |
| Sentences by another AI: refused as they should be | **8 of 10** | 38 of 40 | **35 of 40** | 90% |
| Own new wordings read right, mean of the tasks | **84.5%** | 95.6% | 95.6% | 95% |
| Pairs that differ in one word, both right | **58 of 62** | **58 of 62** | 59 of 62 | 95% |
| Fetch solved, by sentence / by label | 90 / 100 | **72 / 98** | 98 / 98 | 90 |
| Sort solved, by sentence / by label | 94 / 94 | **78 / 94** | 95 / 95 | 80 |
| Tidy solved, by sentence / by label | 88 / 89 | **72 / 78** | 79 / 82 | 70, and at most 5 below the label |
| Scenes with another command than meant, fetch / sort | 5 / 0 | **6 / 0** | 0 / 0 | 5 each |

The sentences differ between the tests, so the columns are not a fair comparison. "By label" means that the policy got the right command without a sentence. The outside sentences were written by other AIs, not by human users. The second author is related to the AI coding agent that helped to write the training sentences.

Reading one sentence takes 12 ms in the median and at most 162 ms on the CPU.

### Reader and keyword matcher

| Third test | Reader | Keyword matcher |
| --- | --- | --- |
| Sentences by another AI, fetch | 50 of 50 | 49 of 50 |
| Sentences by another AI, sort | 40 of 40 | 38 of 40 |
| Sentences by another AI, tidy | 10 of 10 | 7 of 10 |
| Sentences by another AI, to refuse | 35 of 40 | 36 of 40 |
| Own new wordings, fetch | 917 of 1030 | 693 of 1030 |
| Own new wordings, sort | 6052 of 6192 | 4704 of 6192 |
| Own new wordings, tidy | 12 of 12 | 12 of 12 |
| Own new wordings, tidy one kind | 583 of 618 | 501 of 618 |
| Own new wordings, to refuse | 831 of 838 | 838 of 838 |
| Pairs that differ in one word | 59 of 62 | 53 of 62 |
| What an object is for, instead of its name | 3 of 20 | 0 of 20 |
| Object and bin never seen together (second reader) | 2243 of 2304 |  |

The keyword matcher looks for fixed words and the names of objects. It gets the same corrected sentences as the reader. It refuses well and is close to the reader on the outside sentences; the reader is better with new wordings.

### A misread sentence

In the second test, *"I need the screwdrver real quick"* was read as a request for a screw, because of the typing mistake. The robot fetched the wrong object without a fault in its motion. The reader now corrects typing mistakes first.

![Four moments of a fetch scene: the robot brings a screw, although a screwdriver lies next to it](images/failure_misread.jpg)

## New objects

The commands and the networks that find objects know ten kinds. For a new object, the policy was told the name of the most similar known one. The pairs were fixed before the test, and there was no limit to reach. Each object lay alone on the bench:

| New object | Policy is told | Policy | Found | Controller | Policy, known object |
| --- | --- | --- | --- | --- | --- |
| Marker pen | screwdriver | **0 of 50** | 0 | 50 of 50 | 47 of 50 |
| Bearing | nut | **48 of 50** | 48 | 50 of 50 | 50 of 50 |
| Sensor board | pcb | **0 of 50** | 0 | 50 of 50 | 50 of 50 |

The last column is a control: the known object of each pair, also alone on the bench.

The marker pen and the sensor board were never found in the images, so the arm did not even try to grasp them. Every new object that was found was also placed. A likely reason is colour, but this was not tested: the bearing looks like the nut, while the pen and the sensor board have other colours than the screwdriver and the circuit board.

![Four moments of a fetch scene: the blue marker pen lies on the bench, and the arm stays away from it](images/failure_new_object.jpg)

## Demo video

`scripts/make_video.py` renders the demo video from recorded scenes of the third language test. The scenes were picked, and the picture says so and how fast each one is played.

## All missed limits

- Language test 1: own unseen sentences 84.5%, at least 95%
- Language test 1: contrast pairs 58/62
- Language test 1: outside refused 8/10, at least 9
- Language test 2: contrast pairs 58/62
- Language test 2: outside commands 79/100, at least 95
- Language test 2: fetch 72/100, at least 90%
- Language test 2: sort 78/100, at least 80%
- Language test 2: tidy loses 6 scenes against labels
- Language test 2: fetch: 6 scenes with another command
- Language test 3: outside refused 35/40, at least 36

## Not tested

- Real hardware, real cameras, other light or other backgrounds.
- Sentences by human users.
- Objects that are soft or lie on top of each other.
- Thin objects lying flat on the bench; the fingertips cannot get low enough beside them.

## Sources

| Result | Script | Commit |
|---|---|---|
| Classical controller | `scripts/test_motion.py`, `scripts/test_grasping.py`, `scripts/test_tasks.py` | repeated for this page |
| Policy | `scripts/test_policy.py` | aded506 |
| English instructions | `scripts/test_instructions.py` | f3be7f4, f4c921c, c73b6f1 |
| New objects | `scripts/test_new_objects.py` | 5ceb98c |
