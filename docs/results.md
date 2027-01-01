# RIVET: results

This page holds all measurements, with the limits that we missed and pictures of typical failures. Everything is simulation. `scripts/make_results.py` fills the tables from the saved test results.

The classical controller, which reads exact object poses, solved each scene of the tests below. The learned policy sees camera images instead. It met its goals, fetches and sorts with few failures, and fails at about one tidy scene in five. With English sentences, the system passed 11 of 12 checks in our last test. Of three objects it had never seen, it could handle one.

## How we tested

Before each test of the policy and of the instructions we committed the code, the weights, the scenes and the limits. Each test ran once, and we did not use its scenes or sentences for another test.

A scene counts as solved when each named object ends in its place, no other object moves, nothing collides or tips over, and the joints stay within their speed limits. We judge this from the final object poses and all contacts, and ignore what the robot reports. A dropped object that lands in its place would count as solved; we found no such scene among the solved ones of the policy test. The 95% range gives the true success rates that fit a result (Wilson interval).

## Classical controller

The first test sends the hand to random targets on an empty bench.

<!-- table: motion -->

| Motion on an empty bench | Result | Goal |
| --- | --- | --- |
| Targets reached without collision | 200 of 200 | 95% |
| Largest final hand error | 0.010 mm, 0.003° | 2 mm, 1° |
| Largest distance from the straight line | 0.28 mm | 2 mm |
| Highest joint speed, share of the design limit | 91% | 100% |

Next, the controller picks one object from a random pose and places it at a random goal, 50 times per object. We set the grasps of the three held-back objects from their size and never tuned them.

<!-- table: grasp -->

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

The task test uses 3 to 5 objects, or all ten in the last row. In two earlier runs with ten objects the controller solved 99 of 100 scenes each. It failed when it found no collision-free way to carry the pliers.

<!-- table: task -->

| Task | Scenes solved | Mean time |
| --- | --- | --- |
| Fetch | 50 of 50 | 10 s |
| Sort | 50 of 50 | 16 s |
| Tidy | 50 of 50 | 43 s |
| Tidy, all objects | 50 of 50 | 103 s |

## Learned policy

The policy and the controller started from the same 100 new scenes per task.

<!-- table: comparison -->

| Task | Policy | Goal | 95% range | Controller | Time per object | Joint jerk (rad/s³) |
| --- | --- | --- | --- | --- | --- | --- |
| Fetch | **99 of 100** | 90% | 95 to 100% | 100 of 100 | 8.4 / 9.8 s | 192 / 74 |
| Sort | **95 of 100** | 80% | 89 to 98% | 100 of 100 | 10.0 / 10.4 s | 191 / 75 |
| Tidy | **72 of 100** | 70% | 63 to 80% | 100 of 100 | 10.5 / 10.3 s | 209 / 72 |

The range for tidying reaches below the goal, so another 100 scenes could miss it. Time and jerk appear as policy / controller. The time per object covers the scenes that both solved. The controller knows exact object poses, while the policy has to find the objects in its images. In training we used recorded object poses as labels for the two networks that find them; they are never an input of the policy. One decision takes 18 ms in the median and at most 81 ms on the CPU.

### The same weights in four tests

We did not change the policy after its test. It ran again in the three language tests, in new scenes, with the right command given as a label. Together that makes 400 scenes per task.

![Solved scenes of the policy in four tests with 95% ranges: fetch 98 to 100, sort 94 to 95, tidy 72 to 89](images/success.png)

<!-- table: repeated -->

| Task | Policy test | Language test 1 | Language test 2 | Language test 3 | Together | 95% range |
| --- | --- | --- | --- | --- | --- | --- |
| Fetch | 99 | 100 | 98 | 98 | **395 of 400** | 97 to 99% |
| Sort | 95 | 94 | 94 | 95 | **378 of 400** | 92 to 96% |
| Tidy | 72 | 89 | 78 | 82 | **321 of 400** | 76 to 84% |

A single test of 100 scenes is a rough measure. Tidying ranged from 72 to 89 with identical weights, so trust the combined number more than any one of them.

### Why scenes fail

<!-- table: cause -->

| Cause, 400 scenes per task | Fetch | Sort | Tidy |
| --- | --- | --- | --- |
| Tipped over or fell | 1 | 8 | 31 |
| Collision | 1 | 10 | 22 |
| Not placed | 2 | 2 | 14 |
| Not picked up | 1 | 2 | 12 |
| **All failures** | **5** | **22** | **79** |

"Not picked up" and "not placed" are scenes that ran out of time.

One of our rules is too strict. We end a scene as "fell" when an object sinks more than 5 mm below the bench top, and a dropped object can do that for a moment when it lands. We found four such scenes among these 1,200 when we went through the recordings. We still count them as failures, and we do not know whether the policy would have solved them.

The pictures show the first scene of each kind in its test. We did not pick them by hand.

**Collision.** The circuit board touches the glass while the hand carries it past. All objects end in their places, and the scene still counts as failed. The policy hears about one object at a time and does not know where the others stand.

![Four moments of a tidy scene: the hand carries a circuit board and brushes the drinking glass](images/failure_collision.jpg)

**Tipped over.** The screw slips out of the fingers on the way to the right bin, lands in front of it and lies at an angle.

![Four moments of a sort scene: the hand loses a screw in front of the right bin](images/failure_tipped.jpg)

**Out of time.** The arm puts the screwdriver on the edge of the tool rack after about 50 s. It does not come back to correct this and waits until the time is over.

![Four moments of a tidy scene: the screwdriver lies across the edge of the tool rack, and the arm stands still](images/failure_timeout.jpg)

## English instructions

A small reader turns each sentence into a command, and the policy gets the command alone. We tested the reader three times and improved it after the first and the second test. Bold marks a missed limit.

<!-- table: language -->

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

Each test had its own sentences, so do not read the columns as a fair race. "By label" means that the policy got the right command without a sentence. Other AIs wrote the outside sentences; no human user did. The author of the second set is related to the AI coding agent that helped us write the training sentences.

Reading one sentence takes 12 ms in the median and at most 162 ms on the CPU.

### Reader against fixed words

The matcher looks for fixed words and object names. It gets the same corrected sentences as the reader.

<!-- table: keyword -->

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

It refuses well and comes close to the reader on the outside sentences. The reader pulls ahead on new wordings.

### A misread sentence

In the second test, the reader took *"I need the screwdrver real quick"* for a request for a screw. The typing mistake misled it, and the robot fetched the wrong object without a fault in its motion. The reader now corrects typing mistakes first.

![Four moments of a fetch scene: the robot brings a screw, although a screwdriver lies next to it](images/failure_misread.jpg)

### Mistakes in the last test

The reader should have refused five sentences that it accepted. Two are clear mistakes: it read *"Fetch the wrench from the bench"* as the hex key, and *"Is the hex nut currently in the left bin?"* as an order. The other three are *"Can you hand me the screwdriver?"*, *"Could you sort all the PCBs into the right bin?"* and *"Are you able to tidy the workbench?"*. Their author meant them as questions, and the reader took them for polite requests. We kept the labels and count all five.

## New objects

The finder networks know ten kinds of objects. For a new one, we gave the policy the name of the closest match, which we had fixed before the test. Each object lay alone on the bench, and we set no goal.

<!-- table: new_object -->

| New object | Policy is told | Policy | Found | Controller | Policy, known object |
| --- | --- | --- | --- | --- | --- |
| Marker pen | screwdriver | **0 of 50** | 0 | 50 of 50 | 47 of 50 |
| Bearing | nut | **48 of 50** | 48 | 50 of 50 | 50 of 50 |
| Sensor board | pcb | **0 of 50** | 0 | 50 of 50 | 50 of 50 |

The last column is a control with the known object of each pair, also alone on the bench.

The policy never found the marker pen or the sensor board, so the arm did not try to grasp them. It placed each new object that it found. We suspect colour and have not tested it: the bearing looks like the nut, while the pen and the sensor board differ in colour from the screwdriver and the circuit board.

![Four moments of a fetch scene: the blue marker pen lies on the bench, and the arm stays away from it](images/failure_new_object.jpg)

## All missed limits

<!-- table: missed -->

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

## What we did not test

We have no results for real hardware, real cameras, other light or other backgrounds, and none for sentences by human users. We also left out soft objects, objects that lie on top of each other, and thin objects flat on the bench, which the fingertips cannot grip.

## Where the numbers come from

The tests save their results in `outputs/`, which is not part of the repository. `scripts/test_motion.py`, `scripts/test_grasping.py` and `scripts/test_tasks.py` test the controller. `scripts/test_policy.py` ran at commit aded506, `scripts/test_instructions.py` at f3be7f4, f4c921c and c73b6f1, and `scripts/test_new_objects.py` at 5ceb98c.
