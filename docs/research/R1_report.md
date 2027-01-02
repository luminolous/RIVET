# R1 — Report of the pilot study

Plan: [R1_pilot.md](R1_pilot.md), locked before the runs, with its later changes at the end. Runs of 2027-01-01 and 2027-01-02. The agent ran everything on the CPU; the owner ran the three GPU trainings.

## Result in short

- **The pilot gives no answer on joint speeds.** Stage A was stopped by its own check before the 20 trainings. H1 to H4 were not tested. They are neither supported nor refuted.
- **No image policy is good enough for the main study.** The three versions of stage B solved 1, 0 and 3 of 100 scenes. The rule asked for 20 in at least one of them.
- By Section 6 of the plan, **there is no main study with images**. A new attempt needs a new plan.

## Stage A: stopped after check 2

**Check 1, the instrument, passed.** Two policies of M5, 60 scenes, all five points met. The correction is noticed, a repeated run differs by less than 0.001 mm, and R can be measured with a standard error of about 0.01.

**Check 2, technical trainings, failed at the 40 mm level.** One training each (seed 100), joint error 0, 100 scenes (2070200 to 2070299). O is the ordinary run, C the one with a correction of 40 mm, N the one without it.

| Policy | Solved in O | in C | in N | O − N at step 10, share of 40 mm |
|---|---|---|---|---|
| 0 mm, with speeds | 48/100 | 32/100 | 6/100 | 0.836 |
| 0 mm, without speeds | 61/100 | 49/100 | 4/100 | 0.847 |
| 40 mm, without speeds | 6/100 | 1/100 | 0/100 | 0.573 |

| Rule | Value | Limit | |
|---|---|---|---|
| Best 0 mm policy in O | 61/100 | 60 | met |
| 40 mm policy in O | 6/100 | 15 | **failed** |
| O − N at 40 mm | 0.573 | 0.6 | **failed** |
| All other points, all three policies | | | met |
| Loss at 40 mm against 0 mm, in O | 55 points | 10 | reported, no stop rule |
| Room for harm at 40 mm, O − N in success | 6 points | 10 | reported, no stop rule |

- The repetition with a joint error of 0.02 rad was not run. Its rule asks for it only if no 0 mm policy reaches 60.
- No other error size was tried, as the plan says. A smaller error may have worked; this is not known.
- The 40 mm policy mostly did not pick the object up: 57 of 100 scenes in O.
- The difference between 48 and 61 is **not** a result about speeds. There was one training each, and the policies of the checks never enter the analysis.

Loss on the fixed samples, as validation / training:

| Step | 0 mm, with speeds | 0 mm, without | 40 mm, without |
|---|---|---|---|
| 3,000 | 0.0586 / 0.0491 | 0.0685 / 0.0495 | 0.0729 / 0.0588 |
| 6,000 | 0.0462 / 0.0301 | 0.0562 / 0.0302 | 0.0575 / 0.0379 |
| 9,000 | 0.0421 / 0.0230 | 0.0522 / 0.0232 | 0.0519 / 0.0289 |
| 12,000 | 0.0412 / 0.0202 | 0.0514 / 0.0209 | 0.0501 / 0.0261 |

The policies of stage A read exact poses, with or without an added error. They are for diagnosis only and are not a result of RIVET's policy.

## Stage B: three image policies

One training each (seed 0), 40,000 steps, no joint speeds, none interrupted. Evaluated once, with the last checkpoint, on the same 100 fetch scenes (2070300 to 2070399).

| | a: encoder from scratch | b: as a, learns object places too | c: frozen DINOv2 |
|---|---|---|---|
| **Solved** | **1/100** | **0/100** | **3/100** |
| 95% interval (Clopper-Pearson) | 0.0 to 5.4% | 0.0 to 3.6% | 0.6 to 8.5% |
| 20 of 100 reached | no | no | no |
| Not picked up | 79 | 73 | 60 |
| Collision | 16 | 21 | 18 |
| Not placed | 3 | 1 | 13 |
| Tipped over or fell | 1 | 5 | 6 |
| An object of the named kind was lifted | 6 | 2 | 21 |
| Joint jerk, root mean square, median (rad/s³) | 12.0 | 39.0 | 56.6 |
| Trained parameters | 7.00 M | 7.02 M | 5.82 M |
| Training time | 63 min | 69 min | 59 min |

Solved objects: a drinking glass (a), and a cable, a hex key and a screw (c). The versions are not ranked: one training each, and the intervals overlap.

**Offline measures** on 100 recorded moves. The target is the hand position 1.3 s ahead. "Followed" is the share of the distance between two objects that the target moves when the images of another scene are shown (99 moves).

| | a | b | c |
|---|---|---|---|
| Step 0, arm at rest: target error, median | 164 mm | 112 mm | 83 mm |
| Step 0: followed | −0.03 | 0.35 | 0.44 |
| Step 7, in motion: target error, median | 8 mm | 14 mm | 10 mm |
| Step 7: followed | 0.23 | 0.18 | 0.17 |

- At the start, no version knows well where the object is. Version a does not react to the images there at all.
- At step 7 of a recorded move, the errors are small although the images count for little. The pose of the arm then already tells where the controller was going. In its own run, a policy does not get this help. This fits the failure, but it was not tested as its cause.

Loss on the fixed samples, as validation / training. It is the error of the actions alone, also for b.

| Step | a | b | c |
|---|---|---|---|
| 8,000 | 0.1158 / 0.0953 | 0.1224 / 0.0765 | 0.1176 / 0.0908 |
| 16,000 | 0.0952 / 0.0666 | 0.1061 / 0.0405 | 0.0956 / 0.0529 |
| 24,000 | 0.0904 / 0.0503 | 0.0995 / 0.0282 | 0.0865 / 0.0374 |
| 32,000 | 0.0884 / 0.0395 | 0.0977 / 0.0224 | 0.0826 / 0.0307 |
| 40,000 | 0.0870 / 0.0363 | 0.0971 / 0.0207 | 0.0817 / 0.0294 |

The validation loss did not rise towards the end, but it stayed 2.4 to 4.7 times as high as the training loss. All versions partly learned the training scenes by heart, b the most.

**Is it a fault of the evaluation?** None was found. In 10 recorded scenes that were set up again, the command was the same, the joint positions were the same, and the images differed by about 1 of 255 levels on average. This rest comes from the JPEG files of the recordings; in the run, images are not compressed. It moved the first target by at most 5 mm (a), 29 mm (b) and 60 mm (c). So b and c are sensitive to it. It does not explain the failure, because the errors in the table above were measured on the compressed images.

## What applies from the plan

| Rule of Section 6 | Outcome |
|---|---|
| Check 1 | passed |
| Check 2, joint error | 0 is possible |
| Check 2, 40 mm | failed: stop and report, no other error size |
| Stage A valid, success can be read, result of stage A | do not apply; the 20 trainings were not run |
| Stage B | no version reached 20 of 100: no main study with images |
| Main study | stop |

No row of the table in Section 3 applies.

## What is not shown

- Nothing about whether speeds slow the reaction or lower success, with good or with weak sight.
- Not that image policies cannot do this task. Three versions with one training each, 1011 moves and one set of settings were tried. Nothing was tuned.
- Not which of the three ways is best.
- Not the effect of leaving out speeds and weighting the first steps. Version a (1/100) cannot be compared directly with the earlier policy (0/50), because the rules of the judge changed in between.
- Nothing about RIVET's released policy. It finds the objects with separate networks and was not changed.

## Acceptance criteria of the plan

| Criterion | |
|---|---|
| Plan, configs and code committed before check 1 | yes, for stage A; the code of stage B was committed before its trainings |
| All 20 policies of stage A reported | does not apply: none was trained |
| Success in O and C; "harm" only by the rule | both reported for check 2; no harm is claimed |
| Stage A read by the table in Section 3 only | no reading is made |
| All versions of stage B reported | yes |
| Old tests pass; no file of a run of M5 to M7 changed | yes |

## Where things are

| | Commit | Folder in `outputs/research/r1/` |
|---|---|---|
| Check 1 | `d6a3021` | `check_1/`, `verdict_check_1/` |
| Recordings and check 2 | `cae4c24` | `recordings/`, `check_2/`, `verdict_check_2/` |
| Stage B | `e6d9373` | `b/`, `b_timing/` |

Every folder holds the commit, the settings, the seeds and the hashes of its data. None of these runs had uncommitted changes.
