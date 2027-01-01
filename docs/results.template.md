# RIVET — Results

All results of the project on one page, including the limits that were missed. Everything is simulation; nothing was tried on real hardware.

`scripts/make_results.py` writes this page from `docs/results.template.md` and the saved test results. The numbers in the tables are not typed by hand.

## In short

- **The classical controller**, which reads exact object poses from the simulator, solved every scene of its tests.
- **The learned policy**, which sees only camera images, met all goals of its test. Fetching and sorting work almost always. Tidying fails in about one scene of five.
- **English instructions** passed {{met}} of {{checks}} checks in the third and last test. Two earlier tests missed more.
- **New objects** are mostly beyond the policy: it could handle one of three.

## How the tests were done

- The policy, the code, the scenes and the limits were fixed and committed before each test of the policy and the instructions, and each test ran once. Afterwards, its scenes and sentences were not used for another test.
- A scene counts as solved only if every named object ends in its place, no other object moves, nothing collides, nothing tips over, and joint speeds stay within the limits. This is judged from the final object poses and all contacts, not from what the robot reports.
- The 95% range shows which true success rates fit a result (Wilson interval).
- The objects are simplified, rigid shapes, and the joint sensors are ideal.

## Classical controller

{{motion_table}}

{{grasp_table}}

One object was on the bench at a time, 50 random trials each. The held-back objects were never used for tuning.

{{task_table}}

There were 3 to 5 objects on the bench, or all ten in the last row. Two earlier runs with all ten objects solved 99 of 100 scenes each; in the failed ones, no collision-free way to carry the pliers was found.

## Learned policy

The policy and the classical controller started from the same 100 new scenes per task:

{{comparison_table}}

Time and jerk are given as policy / controller. The time per object counts only scenes that both solved. The comparison is not even: the controller knows exact object poses, and the policy has to find the objects in the images. In training, recorded object poses were used as labels for the two networks that find them; they are never an input of the policy. One policy step takes {{step_ms}} ms in the median and at most {{slowest_ms}} ms on the CPU.

### The same policy in four tests

The policy never changed after its test. In the three language tests, it ran again in new scenes with the right command as a label, which gives four results for the same policy:

![Solved scenes of the policy in four tests with 95% ranges: fetch 98 to 100, sort 94 to 95, tidy 72 to 89](images/success.png)

{{repeated_table}}

One test of 100 scenes is a rough measure, above all for tidying. All four tests together are the best estimate.

### Why scenes fail

{{cause_table}}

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

{{language_table}}

The sentences differ between the tests, so the columns are not a fair comparison. "By label" means that the policy got the right command without a sentence. The outside sentences were written by other AIs, not by human users. The second author is related to the AI coding agent that helped to write the training sentences.

Reading one sentence takes {{read_ms}} ms in the median and at most {{slowest_read_ms}} ms on the CPU.

### Reader and keyword matcher

{{keyword_table}}

The keyword matcher looks for fixed words and the names of objects. It gets the same corrected sentences as the reader. It refuses well and is close to the reader on the outside sentences; the reader is better with new wordings.

### A misread sentence

In the second test, *"{{misread}}"* was read as a request for a {{misread_kind}}, because of the typing mistake. The robot fetched the wrong object without a fault in its motion. The reader now corrects typing mistakes first.

![Four moments of a fetch scene: the robot brings a screw, although a screwdriver lies next to it](images/failure_misread.jpg)

## New objects

The commands and the networks that find objects know ten kinds. For a new object, the policy was told the name of the most similar known one. The pairs were fixed before the test, and there was no limit to reach. Each object lay alone on the bench:

{{new_object_table}}

The last column is a control: the known object of each pair, also alone on the bench.

The {{never_found}} were never found in the images, so the arm did not even try to grasp them. Every new object that was found was also placed. A likely reason is colour, but this was not tested: the bearing looks like the nut, while the pen and the sensor board have other colours than the screwdriver and the circuit board.

![Four moments of a fetch scene: the blue marker pen lies on the bench, and the arm stays away from it](images/failure_new_object.jpg)

## Demo video

`scripts/make_video.py` renders the demo video from recorded scenes of the third language test. The scenes were picked, and the picture says so and how fast each one is played.

## All missed limits

{{missed}}

## Not tested

- Real hardware, real cameras, other light or other backgrounds.
- Sentences by human users.
- Objects that are soft or lie on top of each other.
- Thin objects lying flat on the bench; the fingertips cannot get low enough beside them.

## Sources

| Result | Script | Commit |
|---|---|---|
| Classical controller | `scripts/test_motion.py`, `scripts/test_grasping.py`, `scripts/test_tasks.py` | repeated for this page |
| Policy | `scripts/test_policy.py` | {{commit_policy}} |
| English instructions | `scripts/test_instructions.py` | {{commits_language}} |
| New objects | `scripts/test_new_objects.py` | {{commit_new}} |
