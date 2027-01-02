# R2 — Do joint speeds slow the reaction even when sight is good?

Status: **approved by the owner on 2027-01-02 and locked.** The decisions are in Section 9. Before them, no code had been written and nothing had been trained or evaluated for R2.

## Goal

Find out, with seven new trainings per condition, whether a policy that reads joint speeds follows a corrected reading of the object's place less than one that does not, although its sight is good.

| | Question | Role |
|---|---|---|
| Q1 | Do joint speeds lower R, with good sight? | main, tested |
| Q2 | Does success drop too, in the ordinary run (O) and in the run with a correction (C)? | second, tested with little power |
| Q3 | Does the validation loss hide this? | exploratory, described only |

R is the share of a 40 mm correction that the hand has followed at step 10. Runs, measure and code are those of R1 (`docs/research/R1_pilot.md`, Sections 2.4 and 2.5).

## 1. Where the hypothesis comes from

**The hypothesis was made after looking at data.** R1 measured R for four policies, for other purposes:

| Policies | Joint error in training | R with speeds | R without | Difference |
|---|---|---|---|---|
| Check 1 of R1: finders, `small_noconf_*` | 0.02 rad | 0.54 | 0.72 | −0.18 |
| Check 2 of R1: exact places | 0 | 0.42 | 0.68 | −0.26 |

The same at step 10 in millimetres. C − N is the correction that was followed, O − N is the most that was possible:

| | C − N, with / without | Difference | O − N, with / without |
|---|---|---|---|
| Finders | 18.3 / 22.1 mm | −3.8 mm | 33.9 / 30.8 mm |
| Exact places | 14.1 / 22.9 mm | −8.8 mm | 33.4 / 33.9 mm |

- **With finders, about a third of the difference in R comes from the divisor O − N**, which was larger with speeds. With one common divisor, the difference would be −0.12 instead of −0.18. This is why Section 3 also asks for a difference in millimetres.
- There was **one training per model**. The differences may come from the chance of a training. They are a hint, not evidence.
- R1 expected the opposite: its H2 said that speeds do *not* slow the reaction to a relevant degree with exact places.
- Effects that are noticed because they are large are often smaller when repeated.
- An older probe points the same way: in mid-motion, the finder policy with speeds followed a swapped estimate less (109 against 161 mm; `research_handoff.md`, 2.4). It used the same two models, so it is no second piece of evidence.

**Evidence about success points both ways.** Exact places: 48/100 with speeds, 61/100 without (O). Finders: 80/100 with speeds, 67/100 without (M5, other scenes). So Q2 has no expected direction.

**None of these models and none of their scenes enters R2**, neither the analysis nor a table of results. They appear in this section, in the power estimate and in the choice of limits, and the report will say so.

## 2. Design

Two kinds of sight × with or without joint speeds × training seeds 10 to 16 = **28 trainings on the CPU**. Seeds 0 and 100 were used before; 1 to 4 were named in R1 and are avoided.

| | Exact places | Finders |
|---|---|---|
| The policy reads | the exact pose, for diagnosis only | place and direction that the two released finders and the tracker get from the images |
| Error of the place at the start of a move | 0 | median 1 mm, 90% below 5 mm; 1 of 30 recorded validation moves was 275 mm off |
| Noise on the reading in training | none | 2 mm and 0.035 rad, as in `small_noconf` |
| Everything else | small model (width 128, 2 + 2 layers), 12,000 steps, batch 128, learning rate 3e-4, first 10 steps weighted 3, 299 fetch moves, last checkpoint, no confidence values | the same |

**Within one kind of sight, only `use_speeds` differs.** It removes 13 of 35 state values (7 arm, 6 hand). Two side effects cannot be avoided: 1,664 more parameters (0.2%) and other starting weights. Both policies of a pair get the same batches and the same noise, because the random generator is set again after the model is made.

**The two kinds of sight are not a factor to be compared.** They also differ in the form of the input (12 against 8 numbers), in the noise during training and in the memory of the tracker. Each is a separate repetition of the same question. Their difference is reported without a test.

**Runs.** O, C and N as in R1, with no added error in O: the reading is right in O, 40 mm wrong in N, and 40 mm wrong until step 4 and right from step 5 in C. Within 12 cm, nothing is added. O and C run to the end, N stops after step 14. For the finder policies, the 40 mm are added to their own estimate, as in check 1 of R1.

### Joint error in training: 0

This holds for **all** 28 trainings, with one fallback (Section 5). In training with 0.02 rad, the arm is moved by a random amount while the speeds stay those of the undisturbed path. This can act in both directions:

- It can **create** an effect: positions become a worse guide, speeds do not.
- It can **hide** one: it is a known remedy against copying one's own motion. The hint in Section 1 was smaller with 0.02 rad, but sight differed there too.

With 0, neither happens, and only the input differs. The policy with exact places then repeats a condition that is known to train (61/100 for the better of two).

**Price.** A critic can say that a known remedy was left out. So every claim carries the words "**trained without joint error**". Whether the effect survives with 0.02 rad, as in `small_noconf` and in the released policy, is the open case that matters most in practice. R2 does not answer it. Also, small finder policies were never trained with 0; success may be lower than 67 to 80.

### Scenes

| Seeds | Use |
|---|---|
| 2072000–2072199 | the 200 scenes of the main runs, the same for all 28 policies |
| 2072200–2072299 | technical check (Section 5) |
| 2073000–2073099 | new recordings for the offline measures of Q3 |
| 2079000–2079009 | only to try out scripts, as in R1; the one exception to the rule that used seeds are refused |

None of them was used before, except the last row. Also avoided: 2070000–2071099, the range of R1, although stage A never ran its first 200. 3091000–3091999 is not touched.

## 3. Hypotheses, limits and what refutes them

For training seed *i* and one kind of sight: Gᵢ = R with speeds − R without. G is the mean of the seven. The interval is the two-sided 95% t interval from these seven differences (6 degrees of freedom).

**Limit of relevance: 0.15**, about 5 mm of hand position. It was fixed in R1 before any R was known. It is kept, because a limit chosen now would be chosen with the result of R1 in view. It is a limit for a reaction worth reporting, not for harm.

**Second condition, in millimetres.** R is a ratio. It can fall because less of the correction is followed (C − N) or because more was possible (O − N). M is the mean of the seven paired differences of C − N, with the same kind of interval. R alone guards against policies that only move more slowly; M guards against an effect of the divisor. M has no limit of size, only of direction: −5 mm would follow from 0.15, but it would be set after seeing −3.8 mm.

**Each kind of sight gets exactly one status:**

| Status | Rule |
|---|---|
| **Slowed** | interval of G below 0, G ≤ −0.15, **and** interval of M below 0 |
| **R lower, not confirmed in millimetres** | as above, but the interval of M is not below 0 |
| **Relevant slowing ruled out** | interval of G above −0.15 |
| **Slowing shown, relevance undecided** | intervals of G and M both below 0, but the rules for "slowed" and "ruled out" are not met |
| **Undecided** | anything else |

- They exclude each other. "Slowing shown, relevance undecided" means that G lies between −0.15 and 0 while its interval reaches to −0.15 or beyond. The report then names the direction: speeds slow the reaction, and only the size is open. It does not support H1.
- "Ruled out" includes a small effect; if its interval lies below 0, this is added. If the interval lies above 0, the text says that speeds make the reaction faster.
- "Slowed" shows that there is a slowing, and estimates it at 0.15 or more. It does **not** show that the true slowing is at least 0.15. If it is 0.10 and trainings vary a lot (s = 0.10, Section 4), one kind of sight still meets the rule for G in 9% of studies.

**H1, main: speeds slow the reaction with both kinds of good sight.**

| Exact places | Finders | Reading |
|---|---|---|
| slowed | slowed | **H1 supported** |
| relevant slowing ruled out in at least one | | **H1 refuted**: with at least one kind of good sight, a slowing of 0.15 or more is ruled out. The status of each is named |
| anything else | | **H1 undecided** |

- H1 needs both tests, so no correction for two tests is needed.
- If only one kind is slowed, this is a claim chosen from two. It then needs the 97.5% intervals of G and M below 0; if it has not, it is called a hint.
- "Undecided" is never written as "no effect". If one kind of sight shows a slowing of undecided relevance, this stands next to the reading of H1.
- If the fallback of Section 5 was used, every claim says "trained with a joint error of 0.02 rad", and that this disturbance itself may have caused or weakened the effect.

**H2: success drops with speeds.** D = solved with speeds − without, in points, for each kind of sight and each of the runs O and C.

- *Drop:* interval below 0 and D ≤ −10 points. *Rise:* the mirror image. *Relevant drop ruled out:* interval above −10. Otherwise undecided.
- Four chances to find a drop, so each interval is 98.75%.
- The word **"harm"** is used only for a drop. If R is lower and success is not, the text says: "speeds slow the reaction to a corrected reading; no drop in success was shown".
- A drop in O alone is not explained by the reaction, because O has no correction.

## 4. Analysis

**Unit of repetition: the training seed.** Scenes and policies are never counted as repetitions.

1. All 28 policies one by one: R with both parts in millimetres, success in O and C with Wilson intervals. Then the seven differences. Means last.
2. Main test as in Section 3.
3. **Checks of the main test,** reported, never decisive: R with one common divisor for both policies of a pair (the mean of their O − N); R without scenes in which the hand came within 12 cm before step 10 in any run of either policy; for finders, R without scenes in which their own estimate was more than 20 mm off at step 0 or 5 in either policy; analysis of variance with the seed as block; number of seeds with a negative difference. If one points to another reading, this stands next to the result.
4. The course of R from step 6 to 13, the speed at step 5 and the way done by then. They show whether the reaction is later or weaker, and whether one policy simply starts more slowly. Described only.
5. Single pairs of policies: McNemar test, about the choice of scenes only.

**Q3, exploratory.** No test, no limit, no claim beyond "in these trainings":

- **Within each of the four conditions,** across the seven seeds: does a lower validation loss go with a higher R or more success? This is the fairer question, because nothing but chance differs. Seven points give a picture, not a correlation worth a number with an interval.
- **Across the 14 pairs:** how often do speeds lower the loss and R at the same time? A high count is **expected beforehand** and proves little: speeds are one more input that helps to predict scripted motion, and in both pairs of R1 the loss was already lower with speeds (0.066 against 0.084; 0.041 against 0.051). The count only restates this together with the answer to Q1. If it is high, the text says "a lower validation loss did not show the slower reaction", not that the loss "hides" something.
- The same for two offline measures of R1: target error at step 7, and share followed when the place is swapped. This shows whether a cheap probe sees what the loss does not.
- The validation loss comes from 30 moves and is compared only within one kind of sight.

### Are seven seeds enough?

s is the spread of the **paired** difference between training seeds. It is unknown: no configuration was ever trained twice. What is known:

- The choice of scenes adds only 0.010 to 0.016 to a difference of R with 60 to 100 scenes, less with 200. The rest is the chance of a training.
- If two policies of a pair vary by 0.035 to 0.07 each and independently, s is 0.05 to 0.10. This is an assumption. For comparison, Lu et al. 2026 report 0.7 to 3.7 points of success between seeds, for other policies.

Simulated with the full rule for H1 (G and M, both kinds of sight). Normal spread; spread of M is 34 mm × s, correlated with G by 0.8 (assumed):

| s | Interval of G, half width | H1 supported, if the truth is as in Section 1 | … if it is −0.15 and −0.20 | One sight ruled out, if the truth is 0 |
|---|---|---|---|---|
| | **5 seeds / 7 seeds** | | | |
| 0.03 | ± 0.04 / 0.03 | 99% / 100% | 50% / 50% | 100% / 100% |
| 0.05 | ± 0.06 / 0.05 | 88% / 94% | 49% / 50% | 100% / 100% |
| 0.07 | ± 0.09 / 0.06 | **69% / 84%** | 42% / 48% | 94% / 100% |
| 0.10 | ± 0.12 / 0.09 | **42% / 62%** | 26% / 40% | 71% / 91% |
| 0.14 | ± 0.17 / 0.13 | 19% / 37% | 11% / 24% | 45% / 66% |

"As in Section 1" means G = −0.18 and −0.26, M = −3.8 and −8.8 mm. For −0.15 and −0.20, M is −3.8 and −6.8 mm.

- **Seven seeds are enough if s is at most about 0.07.** They then find a true effect of the size of R1 in 84% of cases; five would have found it in 69%. At 0.10 the chance is 62%. The weak spot is the finders with their −3.8 mm.
- If the true effect is near the limit of 0.15, at least half of all studies miss it, with any number of seeds.
- If the true slowing is only 0.10, one kind of sight mostly ends as "ruled out" or as "slowing shown, relevance undecided": 60% and 33% at s = 0.05, 36% and 33% at 0.07.
- **No seed is added after results are seen.** The measured s is reported, as the basis for a later study.

**Success has little power.** The choice of 200 scenes alone gives a spread of about 4 points per pair. With a spread of 7 points, a true drop of 10 points is found in 42% of cases, of 15 points in 93%; with a spread of 10 points, in 26% and 65%. If there is no effect at all, a relevant drop is ruled out in 62% and 31%. So Q2 can hardly show that speeds are safe either. Part of the spread is the evaluation itself: one finder policy once solved 28, 26 and 29 of the same 50 scenes (`research_handoff.md`, 2.3). An undecided Q2 is likely, and this is accepted.

## 5. Technical check, validity and stop rules

**Technical check, before the 28 trainings.** Two finder policies with joint error 0 and training seed 101, with and without speeds. 100 scenes (2072200–2072299), runs O, C and N. Exact places need no check; R1 did it.

It passes if

1. the better of the two solves at least 40 of 100 in O; and
2. both meet points 1 to 4 of check 1 of R1: C and N equal until step 5 (0.5 mm), fastest joint at 0.4 rad/s or more at step 5 in 90% of the scenes, hand beyond 12 cm until step 10 in 90%, O − N at least 0.6 of 40 mm.

*Why 90% beyond 12 cm and not 95% as in R1.* The exact policies of R1 had 97 and 98%. With a true 97%, one run of 100 scenes misses 95% by chance in 8% of cases, and there are several runs.

These two policies never enter the analysis. **The check shows only whether each point is met**, neither R nor which of the two solved more. The scripts of R1 print such numbers: the trainer prints the validation loss, the evaluation the solved scenes, the check R. In R2 all of this goes to log files that nobody opens before the analysis. This holds for the 28 policies too. A test covers all three.

*Fallback.* If point 1 fails, the joint error is 0.02 rad in **all** trainings. Then four policies (both kinds of sight, seed 101) are trained with it and checked by the same points on the same scenes; each kind of sight must pass. If this fails too, or if point 2 fails: **stop and report.** No third value.

*Why 40 and not 60 as in R1.* The best exact policy of R1 solved 61. With a limit of 60 for a mean, the study would be invalid about half the time by chance. The number only has to show that the policies can do the task. It was chosen knowing the 61 and 48 of R1.

**The study is valid for one kind of sight if**

- at least one of its two groups solves 40% on average in O;
- O − N is at least 0.6 of 40 mm on average in both groups;
- C and N are equal until step 5 in every policy;
- in both groups, on average over the seeds, at least 90% of the scenes are in motion at step 5 and at least 90% stay beyond 12 cm until step 10, in every run.

If one kind is invalid, it gets no status, H1 is "not tested", and the other is reported alone under the rule for a single claim. If both are invalid, nothing is read. Numbers are always shown.

**Success can be read** for a run if at least one of the two groups solves between 15% and 95% on average. Otherwise nothing is said about it.

**Other stop rules**

| Case | What happens |
|---|---|
| **The training itself fails:** the program crashes, or the loss is not finite | counts as a failure. Repeated once with the same seed, and named. A second failure: stop |
| **Something outside breaks it off:** the laptop is switched off, sleeps or restarts, or the session ends | does **not** count as a failure. Repeated from the start with the same seed, as often as needed, and noted |
| A training ends normally but solves nothing | stays in |
| The analysis script fails on real data | stop, show the error; no change without the owner |
| A limit, measure, seed or hypothesis would have to change | stop |
| The new estimates lead away from the recorded object in some training moves | these moves are left out for both policies of a pair, as the released code does; the number is reported |

**How the two are told apart.** A training writes what state it is in. If it ends by an error of its own, it writes "failed" with the reason; a crash that leaves no time for this is recognised by the exit code of the process. If a training is still marked as running but no process holds it, something outside broke it off. A training that only pauses while the laptop sleeps, and then goes on by itself, is not broken off; its numbers do not depend on time. In both cases the old folder is **renamed, never deleted**, and every case goes to a list that the report shows.

No look at results by condition before all 28 policies are evaluated. The analysis runs once.

## 6. What cannot be concluded

- **The finders were trained separately, and only once.** All 14 finder policies share one pair of finders (seed 0). The result holds for these finders. It says nothing about sight that is learned together with the policy, which is where the 0/50 of `policy_fetch` and stage B of R1 belong. The finders also saw the images of the training moves. How much better they are on those moves is measured again in package 2, because the stored estimates of the training moves come from an older version.
- **Nothing about weak sight**, and no interaction "only when weak". There is no weak condition here.
- **A lower R is not by itself a fault.** It is a slower reaction to an artificial jump of 40 mm that never occurs in training. At such a conflict, training does not say what is right. A policy that trusts its motion may also be smoother or safer against single wrong readings.
- **Not why.** Leaning on speeds as a shortcut, a smoother course, or training that ends at another point would all lower R. Without speeds, the policy still reads joint positions and the hand pose.
- **Not which speeds.** Arm and hand speeds are switched together.
- **Only this setting:** trained without joint error, the small model, fetch, ten known objects, 299 scripted moves, one moment as input, averaged predictions, simulation. The small model with exact places solves about half of the scenes, while the large one solved 150 of 150. So "good sight" does not mean "good policy". Large models were not tried.
- **Not the released policy.** It is larger and was trained with a joint error of 0.02 rad.
- **Exact places are for diagnosis** and are never reported as a result of RIVET's policy.
- H1 was made from data of this project. A supported H1 is one confirmation in the same simulation, not an independent one.

## 7. Steps and packages

Two packages, one stop at the end of each. The general rules of `.agents/r1_packages.md` (git, start and end of a package, early stops) apply with "R2" for "R1". **The owner makes every commit. No push.**

Nothing in `src/rivet/` changes. Reused unchanged: the runs O, C and N (`sight.py`), R (`response.py`), and the statistics of `analyse_stage_a.py`. **New code is needed for:**

- training with finders: the trainer of R1 changes `object_pose`, which finder samples do not have, and does not store the finders in the checkpoint, without which the policy cannot run;
- the swap probe for estimates instead of poses;
- the config: the scripts of R1 always read `r1.yaml`, also inside their worker processes, so the name of the config has to go with every job;
- estimates in another folder: `find_objects.py` always writes to `outputs/dataset/`.

`configs/research/r1.yaml` and the results of R1 stay as they are. The scripts of R1 are reused by import; if one has to take another config as an argument, its behaviour for R1 does not change and the tests of R1 stay as they are.

**Package 1: lock and code**

1. Copy this plan unchanged to `docs/research/R2_speeds_good_sight.md`.
2. `configs/research/r2.yaml` with everything from Sections 2 to 5, and the seeds used by R1 in the list of used seeds.
3. Scripts in `scripts/research/`: estimates of the present finders for both splits and the new recordings, written to `outputs/research/r2/` (the file in `outputs/dataset/` is out of date and is **not** overwritten); training for both kinds of sight; evaluation; technical check; offline measures; analysis.
4. Tests in `tests/`: both policies of a pair get equal batches, noise and readings; only `use_speeds` differs in their configs; exact poses never reach a finder policy; O adds nothing to the reading; every status of Section 3 and that exactly one always applies, every rule of Section 5 and the single claim, on made-up numbers; the quiet output of training, evaluation and check; a finder checkpoint holds its finders; the config reaches the worker processes; used seeds are refused, except those for trials; a training broken off from outside starts again without being counted, a crash and a loss that is not finite are counted, a second failure stops, and no old folder is deleted. A 50-step trial of all four conditions.
5. All tests, `ruff`, review by a fresh subagent.
6. Stop: commit by the owner.

**Package 2: all runs and the report**

1. Estimates and recordings. Technical check, with the fallback if its rule asks for it.
2. 28 trainings, two at a time: always the two policies of one pair together, so that both meet the same conditions.
3. Evaluation of all 28, offline measures, analysis once.
4. Report `docs/research/R2_report.md`: all policies, all statuses, what is not shown.
5. Stop: commit by the owner. Nothing new starts before the owner has had the results reviewed.

A third package is not needed: nothing between the trainings and the evaluation needs a commit or a decision. If a rule of Section 5 says stop, package 2 ends there with a short report.

## 8. Time and storage

Everything runs on the CPU, by the agent. Times are estimates from R1 on this laptop.

| Work | Time |
|---|---|
| Package 1, code and tests | not estimated |
| Estimates of the finders; 100 recordings | 10 min; 5 to 10 min |
| Technical check: 2 trainings, 600 scenes | about 1.5 h; 3 h more if the fallback is needed |
| 28 trainings, two at a time | about 12 h (a pair took 52 min in check 2 of R1) |
| 11,200 full and 5,600 short scenes | 8 to 11 h (check 2: 900 full scenes in 40 min; finder policies are slower) |
| Offline measures, analysis | below 30 min |
| **Package 2** | **22 to 26 h** of computing, 3 h more with the fallback; the laptop must stay awake and plugged in |

| Storage in `outputs/research/r2/` | Size |
|---|---|
| 30 to 34 runs, last checkpoint, hand paths | about 0.7 GB |
| Recordings and estimates | about 0.2 GB |
| **Together** | **about 0.9 GB**; 94 GB are free |

An interrupted package goes on: finished runs are kept, and a training that was broken off starts again (Section 5).

## 9. Decisions of the owner, 2027-01-02

1. Seven seeds (10 to 16), 28 trainings.
2. Joint error 0, with the fallback of Section 5.
3. H1 needs both kinds of sight and the condition in millimetres.
4. New status "Slowing shown, relevance undecided" (Section 3). The rule for H1 does not change.
5. A training that is broken off from outside is repeated and noted, but not counted as a failure (Section 5).

Limits, measures and scenes are those of the draft. Before this decision, a fresh subagent had reviewed the draft.

## Acceptance criteria

- [ ] Plan, config, code and analysis script are committed before the first run.
- [ ] All 28 policies are reported one by one, also if the study is invalid.
- [ ] Every status follows from Section 3, and "harm" is used only by its rule.
- [ ] The report says that the hypothesis came from R1, and no model or scene of R1 is in its results.
- [ ] Old tests pass; no file of a run of M5 to M7 or of R1 has changed.

## Changes after locking

None.
