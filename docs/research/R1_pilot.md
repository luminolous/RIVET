# R1 — Pilot study: joint speeds and the quality of what the policy sees

Status: approved by the owner and locked, 2027-01-01. No training or evaluation of this study had been run at that time.

## Goal

Decide whether the research is worth continuing. The pilot does not answer the research questions.

| | Question | What the pilot can say |
|---|---|---|
| RQ1 | Do joint positions and speeds harm a policy only when its image representation is weak? | Stage A: joint **speeds** only, with an artificial error in place of images. It measures how well a policy reacts to a corrected reading, and whether success suffers. Joint positions are not tested (Section 2.8) |
| RQ2 | What helps most: a better representation, more data, or a method that limits the robot state? | Nothing yet. Stage B only looks for an image policy good enough to compare on |
| RQ3 | Can the problem be detected before the robot runs, although the loss looks good? | Stage A gives descriptive numbers on 20 policies; no claim |

All three are questions. Section 3 says which results would count against our guess.

## Inputs

- `.agents/research_handoff.md`, `outputs/m5_2/tolerance.csv`, `outputs/m4_4/tolerance.py` and `swap.py`
- `outputs/dataset/train.h5` and `validation.h5`
- The image model of commit `d51faed`, which the present code no longer has
- Malili 2026 (arXiv 2611.17658v2), Zhao et al. 2025 (arXiv 2509.18644v2) and Lu et al. 2026 (arXiv 2602.12032v1), all read in full

## Out of scope

- Claims about RQ2, sort and tidy, other simulators, a real robot
- Changes to `src/rivet/`, the released configs, tests or weights
- Runs in `outputs/runs/` (read only)

## 1. Closest paper: Malili 2026

### What the paper does

- robomimic Square and Can, 200 human demonstrations each, robosuite; a diffusion policy and an MLP; two training seeds; 30 to 60 episodes per policy.
- Input: object pose, end-effector pose and two finger positions. **No images** (Sections 4.1 and 6). **Joint speeds are not in the input**, and no speeds of any kind are listed.
- **No robot experiment removes the robot state.** The toy tasks (Appendix B) have only the task phase as clean input, which is a related case but not a comparison with and without state.
- Main finding: the policy weights a noisy object reading by V / (V + s²), where V is the error variance of what the robot state alone says about the object. More training noise means less use of the reading. For diffusion, less use goes with less success.

### Correction of our first reading

"The error is redrawn at every step" holds only for the main training condition. The paper also has:

- an error **held constant within each demonstration** in training, tested with the MLP on Square: the share of the reading used was 0.660, against 0.602 for independent errors; this was not a relevant difference by its registered rule (Table 3, test D3);
- a **persistent offset during a whole episode** in the closed loop, ±10 mm and 20 or 40 mm (Sections 4.5 and 5.4). All 15 policies that could be tested followed it more than their open-loop weight suggests.

For a policy that reads one moment, as ours does, the kind of error in training can matter only through memorising: step by step, both kinds give the same distribution of inputs. During the run it does matter, and that part is already in the paper.

### Same, different, new

| Topic | Malili | Stage A | Still new? |
|---|---|---|---|
| Artificial error of the object place, in training | yes, several sizes | yes, one size against none | no |
| Constant error within a move or episode | yes, in training (MLP) and in the closed loop | yes, in both at once | hardly |
| More error, less use of the reading | yes, with a formula | not tested | no |
| Robot state predicts the object, and the policy uses that | yes | assumed | no |
| In the closed loop, a policy follows a constant error because its own motion agrees with it | yes (Sections 3.4 and 5.4) | assumed; the reason for Section 2.1 | no |
| **Same policies with and without joint speeds** | no | yes | **yes** |
| **The reading changes while the hand moves** | no; the offset is there from the start | yes, the main measure | **yes** |
| **Does the effect of speeds depend on the error in training** | no | yes | **yes** |
| Error only while the hand is far away | no | yes, like a distant camera | yes, minor |
| Ten object kinds, scripted demonstrations, 7-joint state | no | yes | minor |
| Images | no, named as open | stage B only | **yes, in the main study** |

### Two papers on images and robot state

| | Zhao et al. 2025 | Lu et al. 2026 |
|---|---|---|
| Finding | Without robot state, image policies reach new places better: on average 0 to 85% for height and 6 to 64% for horizontal shifts | With robot state, policies solve on average 15.8% less than with images only, because vision is learned less when the motion changes |
| On familiar places | **No difference:** 1.0 against 1.0 in three tasks, 0.938 against 0.945 in LIBERO | A difference already on familiar places |
| Robot state | end-effector pose or joint angles; no speeds named | gripper pose and opening. No speeds named, but five moments in a row, so speeds can be worked out |
| Remedies compared | no state, noise on the state, more varied data, other fine-tuning | no state, an extra image loss, random masking of the state, MS-Bot, and their own GAP |
| Amount of data | 50 to 300 demonstrations, with and without state | not varied |
| Quality of sight as a factor | cameras varied; with state, both camera settings gave 0 in the shifted tests | not varied |
| Repetition | 30 real trials per test; no training seeds named | 5 seeds with 100 scenes in simulation; spread 0.7 to 3.7 points |

What this means for us:

- "Robot state can harm an image policy" is not new, and neither is removing the state.
- The two disagree on familiar places. **When** it harms (RQ1) is therefore still a fair question.
- **RQ2 is partly answered.** Lu compares several ways to limit the state; Zhao compares data amounts with and without it. New would be the comparison of all three kinds of remedy, including a better representation, with one policy and one task. GAP, masking and no state must be among the methods.
- Lu replaces a policy for 10 steps to see when vision matters. This is the closest relative of our new measure. Ours changes what the policy reads, not which policy acts.

### What to cut

1. No test of the formula V / (V + s²), no comparison of constant and redrawn errors.
2. No claim that a constant error is followed, or that more error lowers success.
3. The 20 mm level, by decision of the owner. The saved time goes into five training seeds.

## 2. Stage A: quality of sight set on purpose

### 2.1 Why success alone cannot be the main measure

The owner's argument: with an error that stays the same during a move, the policy's own motion agrees with the wrong reading. Then speeds cannot change much, even if the policy relies on them.

**The argument is right.** In training, the speeds come from the controller and point to the true object, so they correct the reading. In the run:

1. At step 0 the arm stands still. Only the reading says where the object is, so the hand leaves for the wrong place.
2. From then on, the speeds point to the same wrong place as the reading. Two sources that agree give the same answer, whatever weight each has.
3. Within 12 cm, the exact pose appears for every policy.

Malili's Section 3.4 derives the same. There, policies followed a constant offset far more than their open-loop weight suggests. So the first version of this plan could have reported "H1 refuted" only because of its design.

Three additions, none of which saves the old measure:

- The ordinary evaluation does contain one correction: the jump at 12 cm. But the hand hovers there almost at rest (fastest joint about 0.07 rad/s at step 15), so the speeds say little at that moment.
- The agreement is not perfect. Small deviations of the policy can add up. This may cause a small effect, in an unknown direction.
- Speeds can change success in the grasp or the carry. That would be real, but has nothing to do with weak sight.

Therefore the reading must change **while the hand moves**.

### 2.2 Conditions

Two error sizes in training (0 and 40 mm) × with or without joint speeds × training seeds 0 to 4 = **20 trainings**.

- `use_speeds` true or false. This removes 13 of 35 state values (7 arm, 6 hand). The switch exists.
- Everything else is the same: the small model (width 128, 2 + 2 layers, 4 heads, dropout 0), 12,000 steps, batch 128, learning rate 3e-4 with 500 steps of warm-up, weight decay 1e-4, averaged weights 0.999, first 10 steps weighted 3, 299 fetch moves of `train.h5`, last checkpoint, execution as in `policy_fetch_exact.yaml`.
- Everything runs on the CPU. Checkpoints are never chosen by loss or success.

### 2.3 The error in training

- The offset lies in the plane of the bench. It has a fixed length and a random direction, as in `tolerance.py`. The direction of the object is not changed, because the question is about its place.
- It applies at every step in which the hand (`grasp_tcp`) is more than 0.12 m from the true object, in three dimensions. Otherwise the exact pose is given.
- It is constant within one move. The place relative to the hand is computed from the wrong place, so both inputs agree.
- Each move has a bank of 64 offset directions, and each use of a sample takes one of them. With a single direction per move, the policy could learn 299 wrong places by heart, which would be a different problem. A training takes about 60 passes.
- Directions depend on training seed and move only. The order of batches is the same within a seed; the random generator is set again after the model is built, because the two state sizes use up different amounts of random numbers.

**Why 40 mm.** In `tolerance.csv` (error only beyond 12 cm, 100 scenes, a large policy trained **without** error), 10 mm with 10° gave 100/100, 20 mm with 20° 85/100 and 40 mm with 20° 65/100. 40 mm is the largest tested size and leaves room in both directions. Two limits:

- These numbers also contain a turn; the loss from the place alone is probably smaller. Training with the error may change it either way.
- 40 mm is much better than what `policy_fetch` made of its images: its target was 128 mm off at the first step, and 146 mm is what the mean target gives. Stage A tests a **moderately** weak sight. A missing effect would not prove that there is none at 130 mm.

### 2.4 Three evaluations of each policy

Each policy solves the same 200 scenes three times. W is the true place, s the size it was trained with (0 or 40 mm), and u a direction that depends on the scene only.

| Run | Reading while the hand is beyond 12 cm | Purpose |
|---|---|---|
| **O**, ordinary | W + s·u from the start | success; where the hand goes if it knows the better reading from the start |
| **C**, correction | W + (s + 40 mm)·u at steps 0 to 4, W + s·u from step 5 on | success; the reaction |
| **N**, no correction | W + (s + 40 mm)·u | where the hand goes without the correction. Stopped after step 14 |

Within 12 cm the exact pose appears in all runs. C and N are identical until step 5.

**Size and direction.** The correction is 40 mm long and points along the error, toward the true object. At both levels the reading becomes exactly 40 mm better: 80 to 40 mm, or 40 to 0 mm. So following it is right at both levels, and not following it can cost success. Turning the error to another direction at the same length was considered and rejected: the new reading would be as wrong as the old one, and a slow policy would even end up closer to the object.

**The input stays familiar.**

- After the change, the error is as large as in training.
- Before it, the policy sees what it would see with an object at W + 40 mm·u. It cannot tell the difference, because that is a normal place with a normal error. For this, u is drawn again until W + 40 mm·u lies in the area where objects are placed. Among the recorded training objects, at least 68% of all directions fit, for most of them all.
- At 40 mm, the conflict after the change is also familiar. The motion points 40 mm beside the reading, as in every training sample of this level.

**The 0 mm condition** uses the same runs, so scenes, direction and size of the correction are equal. Its weakness: in training, the motion and the reading never disagreed. A disagreement of 40 mm is new to these policies, and training does not determine what they do with it. The comparison between 0 and 40 mm is therefore also one between an unfamiliar and a familiar conflict. This cannot be removed: a policy that has seen such conflicts is no longer a policy with exact sight. The result at 0 mm says what these policies do, not what they have learned to do.

**Time: step 5** (0.5 s), the same for all policies and scenes. In the 299 recorded moves:

| Step | Fastest joint, median (rad/s) | Way to the object done | Hand to object, median / lowest 5% (mm) |
|---|---|---|---|
| 4 | 0.49 | 5% | 227 / 158 |
| **5, change** | **0.81** (lowest 10%: 0.63) | 14% | 212 / 149 |
| 7 | 1.20 | 46% | 175 / 128 |
| **10, measured** | 0.51 | 84% | 135 / 122 |
| 13 | 0.06 | 96% | 125 / 119 |

At step 5 the arm is clearly moving and most of the way is still ahead. At step 10 the move is nearly over, but the hand has not yet started down. A change that waits for a certain speed was rejected, because the moment would then depend on the policy.

### 2.5 Measures

**Main measure: share of the correction followed, R, at step 10.** From the hand positions along the bench, projected on the direction of the correction, summed over all scenes of a policy:

R = sum of (C − N) / sum of (O − N)

- 1: the hand is where it would be if it had known the better reading from the start. 0: it ignores the correction.
- O − N is the most that can be expected at this step. Dividing by it keeps a policy that simply moves more slowly from looking like one that ignores the correction. Both parts are reported in millimetres.
- **R stays below 1 even for a perfect policy.** The executed action averages up to 16 predictions, each older one counting 0.7 of the next. At step 10, new predictions make up about 86% of the action. This is the same for all policies, so only differences in R count, not its level.
- The course of R from step 6 to 13 is reported but not tested. If speeds only delay the reaction, the curves meet later.

**Success** in O and in C, as judged by `BenchEnv`, always both.

**Rule for words.** "Speeds harm" is only written if success drops by the rule in Section 3. If only R is lower, the text says "speeds slow the reaction to a corrected reading", and nothing about harm.

**Offline measures,** on 100 new recorded moves: error of the hand target 1.3 s ahead (action 13 of 16), median, at step 0 (arm at rest) and step 7 (highest joint speeds). Each policy gets its own error size. Two probes at these steps:

- **Swapped place:** the object's pose is replaced by that of another move, at least 150 mm away. Result: the share of this shift that the target follows.
- **Speeds set to zero,** and as a second variant speeds from another move at the same step; only for policies with speeds. Zero in mid-motion never occurs in training, so this also measures a strange input.

Also saved: training and validation loss, cause of each failure, success per object kind, joint jerk.

### 2.6 Checks before the 20 trainings

**Check 1: does the instrument work?** With the existing `small_noconf_speed` and `small_noconf_nospeed`, 60 separate scenes, runs O, N and C until step 14. Their estimate from the images is shifted by the same rule; its own error is about 3 mm, so this resembles the 0 mm level. Both policies must pass all points:

1. C and N agree within 0.5 mm at step 5 in every scene, and a repeated run agrees within 1 mm at step 10. (The same checkpoint gave different results before, so this is not certain.)
2. At step 5, the fastest joint moves at 0.4 rad/s or more in at least 90% of the scenes.
3. Until step 10, the hand stays beyond 12 cm in at least 95% of the scenes of each run.
4. O − N is at least 0.6 of 40 mm, averaged over the scenes.
5. The standard error of R over the scenes is at most 0.05.

This is **not a result of the study**. These two policies had one training each, and a joint error of 0.02 rad. Their values of R are saved, but the difference between them decides nothing and is not cited as evidence. If a point fails: stop, report, and change the plan before any training, with other scenes.

**Check 2: technical trainings.** Three policies with training seed 100 and joint error 0: 0 mm with speeds, 0 mm without, 40 mm without. 100 separate scenes each; runs O, C and N, here all to the end.

*Joint error.* The present value of 0.02 rad moves the hand by 6.5 mm (median) while the speeds stay exact. It makes positions less reliable than speeds and is a known remedy against copying one's own motion, so it can hide or distort the effect. It is 0 in all trainings if at least one of the two 0 mm policies solves 60 of 100 in run O. If not, all three are trained again with 0.02 rad, which is then used everywhere and named as a limit. If again none reaches 60, stop.

*The 40 mm level* fails, and stage A stops with a report, if the policy without speeds

- solves fewer than 15 of 100 in run O, or
- does not meet points 2 to 4 of check 1.

Points 2 to 4 must also hold for the two 0 mm policies.

*The old condition "40 mm costs at least 10 points" is no longer a stop rule; it is measured and reported.* Reasons:

- It was there to make sure that success had room to fall. The main measure now is R, which does not need that.
- By the argument of Section 2.1, run O hides much of what a wrong reading does, because the exact pose appears in time. A small loss there does not mean that the policy learned to trust its reading.
- With one training and 100 scenes per side, the difference has a standard error of about 5 to 7 points. As a stop rule, it would often decide by chance.

It still matters for the wording. If the loss is below 10 points, the level is called "less exact sight", not "weak sight", and the study cannot confirm the "weak" in RQ1, whatever R shows.

*Room for harm.* Success in O minus success in N shows how much the correction is worth. If this is below 10 points at 40 mm, run C can hardly show harm. This is then written down **before** the 20 trainings, and a missing drop in success is not read as "no harm".

The policies of both checks never enter the analysis.

### 2.7 Scenes

| Seeds | Use |
|---|---|
| 2070000–2070199 | the 200 scenes of stage A, the same for all 20 policies and all three runs |
| 2070200–2070299 | check 2 |
| 2070300–2070399 | stage B, the same 100 for all versions |
| 2070400–2070459 | check 1 |
| 2071000–2071099 | new recordings of the classical controller for the offline measures |
| 3091000–3091999 | reserved for the main study; not touched in the pilot |

None of them is in Section 5 of the handoff. The new recordings are needed because the recorded validation scenes are in that list. `validation.h5` is used only for the validation loss during training. Training uses the recorded training scenes; that cannot be avoided.

### 2.8 What stage A cannot test

- **Joint positions.** Without speeds, the policy still reads joint positions, the hand pose and the place relative to the hand. The hand position follows from the last of these alone, and the actions are relative to the hand, so it cannot be taken out without another model. By Malili's account, this is what lets a policy guess the object. A missing effect of speeds may mean that the positions already do the harm. The main study needs a group without any robot state, or RQ1 must be narrowed to speeds.
- **The failure of `policy_fetch`.** It was already wrong at step 0, where the speeds are zero. Stage A tests the reaction during the motion, not this.
- **Real corrections.** A real estimate improves gradually. One step of 40 mm is artificial.

## 3. Hypotheses and what would refute them

For one training seed and error size s:

- G(s) = R with speeds − R without speeds
- D(s) = success in run C with speeds − without, in percentage points. Dₒ(s) is the same for run O.

| | Hypothesis | Contrast |
|---|---|---|
| **H1, main** | After training with a wrong reading, speeds slow the reaction, and more so than after training with exact places | G(40) < 0 **and** I = G(40) − G(0) < 0 |
| **H2** | With exact places, speeds do not slow the reaction to a relevant degree | G(0) > −0.15 |
| **H3, harm** | With a wrong reading, speeds also lower success | D(40) < 0 |
| **H4, harm only when sight is weak** | The harm is larger than with exact places, where there is none of relevance | D(40) − D(0) < 0 and D(0) > −10 |

Reason for H1: at 40 mm, the speeds of the controller told the truth and the reading did not, so trusting the motion paid off. Reason for doubt: at 0 mm, motion and reading always agreed. A policy may use either, so speeds could slow it there just as much. Then H2 is wrong, and with it "only when weak".

**Limits of relevance,** chosen before any result:

- **R: 0.15.** With O − N at about 34 mm, this is about 5 mm of hand position. In `tolerance.csv`, 10 mm far from the object cost nothing. So 0.15 is a limit for a reaction worth reporting, **not** for harm.
- **Success: 10 points.**

"Interval" is the 95% interval of Section 4; for success in C and O it is 97.5%.

| Result | Reading |
|---|---|
| Intervals of G(40) and I below 0, and both values −0.15 or lower | **H1 supported:** speeds slow the reaction after training with a wrong reading |
| Interval of G(40) above −0.15 | **H1 refuted:** no relevant slowing at 40 mm |
| Interval of I above −0.15, interval of G(40) below 0 | **H1 refuted in its second part:** the slowing does not depend on the sight |
| Interval of G(0) below 0, value −0.15 or lower | **H2 refuted:** speeds slow the reaction with exact places too |
| Interval of G(40) above 0 | **Wrong direction:** speeds speed the reaction up |
| Interval of D(40) or Dₒ(40) below 0, value −10 or lower | **Harm at 40 mm,** named with the run in which it appears |
| Harm at 40 mm, interval of D(40) − D(0) below 0, interval of D(0) above −10 | H4 supported; only then may the text say "only when sight is weak", and only if the loss in Section 2.6 is 10 points or more |
| H1 supported, no harm | "Speeds slow the reaction." No word about harm. If there was no room for harm, this is said too |
| Harm, H1 not supported | Speeds lower success for another reason, such as the grasp. Our explanation is not supported |
| Anything else | Undecided. Reported as such, not as "no effect" |

Several rows can apply; all that apply are reported.

## 4. Statistics

**Unit of repetition: the training seed**, not the scene.

1. All 20 policies are shown one by one: R with its two parts in millimetres, success in O and C with Wilson intervals, then G, I and D for each seed. Means come after that.
2. **Main test:** G(40) and I are computed for each of the five seeds. Each gets a two-sided 95% t interval from these five values (4 degrees of freedom). H1 needs both, so no correction for two tests is needed. This test does not assume that trainings at 0 and 40 mm vary equally, which is doubtful.
3. **Checks of the main test,** reported but not decisive: analysis of variance with four conditions and the seed as block (12 degrees of freedom); the sign in each seed; C − N in millimetres without dividing; R without the scenes in which the hand came within 12 cm before step 10. If a check points to another reading, this is stated next to the result.
4. **Success:** the same t interval for D and Dₒ. Harm could show in either run, so each gets 97.5%. Also on the log-odds scale, because differences shrink near 0 and 100%.
5. The uncertainty of R within one policy comes from drawing the scenes again (10,000 times). Single pairs of policies are compared with the exact McNemar test. Both cover the choice of scenes only and are never evidence about the method.
6. H2 to H4 are secondary. The course of R, the offline measures and RQ3 are descriptive.
7. For RQ3: rank correlation of R and of success with validation loss, target error at step 7 and share followed in the swap probe, within each error size. Ten policies per size give a hint at most.

**What this can find.** σ is the spread of trainings within one condition; equal in all conditions for this table.

| | Interval | Found with 80% power |
|---|---|---|
| G(40) | ± 1.8 σ | 2.4 σ |
| I | ± 2.5 σ | 3.4 σ |
| D(40), 97.5% | ± 2.2 σ | – |

| σ of R | G(40) found from | I found from |
|---|---|---|
| 0.03 | 0.07 | 0.10 |
| 0.05 | 0.12 | 0.17 |
| 0.10 | 0.24 | 0.34 |

For success, σ = 3 points gives ± 7 for D(40), and σ = 5 points gives ± 11. Lu et al. report 0.7 to 3.7 points between 5 seeds for other policies and tasks; ours is unknown. H1 needs two contrasts at once, so its power is lower than that of each alone. **"Undecided" remains likely if the trainings vary a lot.**

No seeds are added after looking at the results. A failed training (crash, loss not finite) is repeated with the same seed and named. A training that ends normally but solves nothing stays in.

## 5. Stage B: an image policy worth comparing

The owner runs the trainings on the GPU. One training seed (0), no joint speeds, joint error 0, first 10 steps weighted 3.

| Version | Images | Labels from recorded poses |
|---|---|---|
| a | raw images, encoder from scratch as in `policy_fetch` | none |
| b | as a | place of the objects, in training only |
| c | as a, but with a pretrained encoder | none |

Everything else is as in `policy_fetch` at `d51faed`: large model, moves of all three tasks (1011), 40,000 steps, batch 64, learning rate 2e-4, image shift, brightness and contrast. Fetch is evaluated. So (a) differs from the 0/50 run in two known things only: no speeds, and the weight of the first steps.

**(b) Labels.** An extra output on the image tokens tells, for each kind of object, in which image square it lies and where in the square. Its loss is the place and offset part of `ObjectFinder.loss`, with weights 1 and 0.5 as in `configs/finder.yaml`, added to the action loss with weight 1. Nothing is tuned. It is not a direct prediction of coordinates, because that learned the scenes by heart earlier (13 mm in training, 142 mm in validation; log). The extra output is not read by the policy and is removed for the run, and a test shows that exact poses are not an input.

**(c) Pretrained encoder: DINOv2 ViT-S/14**, `facebook/dinov2-small` on Hugging Face.

- 22 M parameters, file 88.2 MB, **Apache-2.0** (from the model page, checked 2027-01-01, revision `ed25f3a`).
- `transformers` is installed in `.venv`. No new package. The owner approved the download, for the start of stage B and not before.
- Frozen. Only a linear layer from 384 to 256 values and the position vectors are trained. Training it too would be another experiment and needs more GPU memory.
- Images are scaled to 112 × 112 and 168 × 112 pixels. With squares of 14 pixels this gives 8 × 8 and 12 × 8 tokens, the same number and the same view per token as in (a). The cost is 12.5% less resolution per side, which may hurt with screws and nuts.

**Evaluation:** last checkpoint, 100 scenes from 2070300, on the CPU by the agent. The same offline measures as in stage A, with the images of another scene in place of the swapped place. The correction run is not used here; how to correct an image in mid-motion is a question for the main study.

**Rule:** the main study goes on only if at least one version solves **20 of 100**. A version that really solves 15% passes by chance in 11% of cases, and one that solves 25% fails in 10%. With three versions, a lucky pass is more likely than that. The versions are not ranked: there is one training each.

## 6. Go and stop rules

| Point | Go on if | Otherwise |
|---|---|---|
| Before any run | plan approved and committed; old and new tests pass | nothing is run |
| Check 1, instrument | all five points, both policies (Section 2.6) | stop; new plan before any training |
| Check 2, joint error | at least one 0 mm policy solves 60 of 100 | once more with 0.02 rad, then stop |
| Check 2, 40 mm | 15 of 100 and points 2 to 4 | **stop and report.** No other error size |
| Stage A is valid | (1) at 0 mm, at least one group solves 60% on average in run O; (2) O − N is at least 0.6 of 40 mm on average in each of the four conditions | **invalid**, not negative. Report it |
| Success can be read | at 40 mm, at least one group is between 15% and 95% in run C | R is still read; about harm, nothing is said |
| Stage A result | H1 supported or undecided: keep speeds as a factor, with the number of seeds from σ | H1 refuted: drop the speed claim; the owner decides whether RQ2 alone is worth it |
| Stage B | at least one version solves 20 of 100 | no main study with images. Report; a new attempt needs a new plan |
| Main study | stage B passed, and the owner approves a separate plan | stop |

Without harm in stage A, RQ1 stays open: the main study may then only ask about the reaction, unless images show harm. **Stage B does not wait for the result of stage A.** Its code is written right after check 2, so that the owner can train early. If stage A stops or is invalid, stage B goes on.

- **Order:** if the GPU trainings and the 20 CPU trainings disturb each other, they run one after the other, and stage B goes first. They count as disturbing each other if the time per GPU step rises by more than 20% against the 200 steps timed alone, or if memory runs short. Stage A then pauses between two trainings, never within one.
- **No influence:** results of stage B change nothing in the plan, the code or the analysis of stage A. The analysis script of stage A is committed before any training and does not read files of stage B.

## 7. Differences that cannot be removed

**Stage A**

- Policies with speeds have 1,664 more parameters (0.2%) and start from other random weights. The training seed fixes batches and errors, not the same start.
- At the same number of steps, the conditions may be trained to different degrees. The loss curves are shown.
- Speeds are taken out for arm and hand together.
- In training, the speeds are those of the controller; in the run, those of the policy itself. This is the effect under study, not a fault.
- The jump from wrong to exact place at 12 cm and the correction at step 5 are artificial. Real image errors shrink gradually and depend on object, view and occlusion.
- At 0 mm, a conflict between motion and reading is unfamiliar; at 40 mm it is not (Section 2.4).
- In run C, the first reading is 40 mm off at the 0 mm level and 80 mm off at the 40 mm level. The correction is equal, the task is not. Success in run C must not be compared directly between levels; only differences between policies with and without speeds are.
- The change comes at a fixed step. A policy that starts later gets it earlier in its move. Speed and way done at step 5 are reported for each condition.
- Near the object, all policies get the exact pose. Stage A says nothing about errors during the grasp.

**Stage B**

- (c) has other image statistics, less resolution, a frozen encoder and far more parameters, not only "pretraining".
- (b) gets information about object places that (a) and (c) never get.
- Training uses the GPU with 16-bit arithmetic, which is not exactly repeatable.

**Between the stages**

- Model size, number of moves, steps and learning rate differ. Results of stage A and stage B must not be put into one table as if only the sight differed.

## 8. Time and storage

Estimates. Where a measured value exists, it is named.

| Work | Who | Time |
|---|---|---|
| Code and tests | agent | not estimated |
| Check 1: 2 policies, 60 scenes, 3 short runs, with images | agent, CPU | 5 to 15 min, not measured |
| 100 new recordings | agent, CPU | 5 to 10 min (600 commands took 32 min) |
| Check 2: 3 trainings and 900 full scenes | agent, CPU | about 1 h; twice that if repeated |
| 20 trainings, two at a time with 6 threads each | agent, CPU | about 3.5 h (two together took 20 min each) |
| 8,000 full scenes (runs O and C) and 4,000 short ones (N) | agent, CPU | 1.5 to 3 h (100 scenes took 0.9 to 2.1 min with 6 processes) |
| Offline measures of stage A | agent, CPU | below 15 min |
| **Stage A** | **CPU** | **6 to 8 h, 1 h more if check 2 is repeated** |
| (a) | owner, GPU | about 70 min (measured for `policy_fetch`) |
| (b) | owner, GPU | about 75 min |
| (c) | owner, GPU | 2 to 3 h, not measured; 200 steps are timed first |
| **Stage B, training** | **GPU** | **about 5 h** |
| Stage B, 3 × 100 scenes with images | agent, CPU | 0.5 to 1 h, not measured |

| Storage in `outputs/research/` | Size |
|---|---|
| 23 to 26 runs of stage A, last checkpoint only, and the hand paths | about 0.6 GB |
| 3 runs of stage B, without the frozen encoder | about 0.7 GB |
| Recordings | about 0.2 GB |
| DINOv2 | 0.09 GB |
| **Together** | **about 1.6 GB**; 96 GB are free |

## 9. Steps

Nothing in `src/rivet/` changes. New code extends the released classes from `scripts/research/`.

| Step | Work | Files | Check | Done when |
|---|---|---|---|---|
| R1.0 | Approve and lock this plan | `docs/research/R1_pilot.md` | owner commits, no push | commit hash in `status.md` |
| R1.1 | Error, trainer, the three runs, offline measures; analysis script, tried on made-up numbers with a known answer | `scripts/research/`, `configs/research/`, `tests/test_research.py` | old and new `pytest`, `ruff`, 50 training steps | all pass and the owner has committed |
| R1.2 | Check 1, instrument | `outputs/research/r1/check_1/` | Section 2.6 | all points reported |
| R1.3 | New recordings, check 2 | `outputs/research/r1/check_2/` | Section 2.6 | joint error fixed, room for harm written down |
| R1.6 | Code of stage B | as R1.1 | tests; time and memory of 200 steps by the owner | commands handed over |
| R1.7 | Three trainings by the owner, evaluation by the agent | `outputs/research/r1/b/` | rule of Section 5 | decision on the main study |
| R1.4 | 20 trainings, three runs each, offline measures | `outputs/research/r1/a/` | every run complete, no uncommitted changes | table of all 20 policies |
| R1.5 | Analysis of stage A | `outputs/research/r1/` | locked script, unchanged | report by the table in Section 3 |

The table is in the order of work. Stage B (R1.6, R1.7) comes after check 2 and before the 20 trainings; R1.7 and R1.4 may overlap by the rule in Section 6. The agent stops and reports after each step.

Tests of R1.1 show at least: with 0 mm, the input equals the exact pose; the offset has the right length, is constant within a move and disappears within 12 cm; C equals N before step 5 and has the reading of O from step 5 on; the correction is 40 mm toward the true object at both levels, and the object it pretends lies in the area; direction and time are the same for all policies in a scene; R is 1 and 0 for two made-up policies with known behaviour; all conditions of a seed get the same batches; policies without speeds do not change when speeds change; no script accepts a used scene seed or writes outside `outputs/research/`; the active branch is `study/proprioception-shortcut`.

Every run folder holds the commit, the full configuration, training seed, scene seeds and hashes of the data files. A run with uncommitted changes is refused, except for tests.

## 10. Locking

- `.agents/` is not in git and stays out of it. At approval, this file is copied unchanged to `docs/research/R1_pilot.md`. The owner commits the copy before check 1. The configs and the code are committed before check 1 as well.
- **No push.** The branch stays on the laptop until the preprint is ready. A local commit fixes the order of plan and runs, but its date cannot be proven to others. The paper must not claim more than that.
- Later changes go to a dated list at the end, with the reason and whether results were known. The text above it is not rewritten.

## 11. Decisions of the owner, 2027-01-01

1. Exact poses with an added error may be an input in stage A. This is an exception to `rules.md`, Section 5, for diagnosis only. It is never reported as a result of RIVET's policy.
2. Locked copy in `docs/research/`; no push.
3. Joint error 0, with the fallback in Section 2.6.
4. 0 and 40 mm with five training seeds. If 40 mm fails in check 2, stop and report.
5. DINOv2 may be downloaded when stage B starts.

6. The revised plan is approved. The loss of 10 points at 40 mm is reported and does not stop stage A (Section 2.6).
7. Stage B does not wait for stage A, goes first if both disturb each other, and changes nothing in stage A (Section 6).

## Acceptance criteria

- [ ] Plan, configs and code are committed before check 1.
- [ ] All 20 policies of stage A are reported one by one, also if the stage is invalid.
- [ ] Success is reported for run O and run C. "Harm" is written only if the rule in Section 3 allows it.
- [ ] Stage A is read by the table in Section 3 and by nothing else.
- [ ] All versions of stage B are reported, also those that fail.
- [ ] The old tests pass, and no file of a run of M5 to M7 has changed.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Training without joint error fails | Rule in Section 2.6 |
| The hand reacts within the averaging of predictions, and R hardly differs between policies | That is a result: no relevant slowing in this system. Other averaging is not tried afterwards |
| The spread between trainings hides the effect | Report "undecided" and σ; choose the seed number of the main study from it |
| Speeds slow the reaction, but success does not change | Say so. No claim of harm |
| No image policy reaches 20 of 100 | Stop; the finders remain the only working way to see |
| (c) is too slow on the laptop | Timed first; the owner decides before the full run |
| The same checkpoint gives different results | Measured in check 1 |

## At the end

- Update `.agents/status.md`. The public README and results page do not change because of a pilot.
- Draft the plan of the main study only if Section 6 allows it. Zhao et al. 2025 and Lu et al. 2026 have been read in full for it (Section 1).

## Changes after locking

**2027-01-01, before R1.3.** Known at this time: the result of check 1, which passed. It concerns two policies of M5. No data of stage A existed, and check 2 had not been run. No limit, interval or measure was changed.

Corrections of `scripts/research/analyse_stage_a.py`. The script read results that Sections 3 and 6 do not allow to be read:

1. If one of the two conditions for a valid stage fails, the reading is only "Stage A is invalid", with the conditions that were not met. The numbers are still reported. Before, the script also wrote "supported", "refuted" or "undecided".
2. If success cannot be read at 40 mm, the script says so and writes nothing about harm or H4. R is still read. Before, it could report harm.
3. If check 2 found no room for harm and no harm was found, `report.md` says that this does not mean that there is none. Before, this was in `result.json` only.

Four details that the plan did not name:

1. Scenes 2079000 to 2079009 are used only to try the scripts out, so that no scene of a check or result is seen early. They count for nothing.
2. The place that the object pretends to have before the correction (Section 2.4) must also lie 0.28 to 0.57 m from the base axis of the arm, not only inside the area on the bench. The simulator has the same rule when it places objects.
3. The interval of D(40) - D(0), for H4, is 97.5%, like the other intervals of success.
4. `ruff` 0.17.8 was installed in `.venv` for the style check named in R1.1.

**2027-01-01, second entry, before R1.3.** Known at this time: only the result of check 1. No data of stage A existed, and check 2 had not been run. No limit, interval or measure was changed.

Changes of `scripts/research/analyse_stage_a.py`, so that `report.md` shows what Section 4 asks for:

1. All checks of the main test and of success stand in `report.md`, not only in `result.json`. If one points to another reading, this is said right below the main result. The main test always decides. "Another reading" means:
   - analysis of variance, and R without near scenes: the rules and limits of the main test give H1 or H2 another status;
   - C - N in millimetres against R, and success in log-odds against points: the interval lies on another side of 0, or includes 0 where the other does not. These have no limit of relevance. Success is not compared if it cannot be read;
   - sign in each seed: only the count is shown.
2. If the stage is valid, the report always names one status of H1: supported, refuted, refuted in its second part, or undecided. Before, "undecided" was missing if another row applied. If both rows of "refuted" apply, the status is "refuted", and a second line says that the small slowing does not depend on the sight.
3. Correction of the row "Harm, H1 not supported" in Section 3. It said that speeds lower success for another reason, also if H1 was only undecided. Now:
   - H1 refuted, because there is no relevant slowing at 40 mm: "Speeds lower success for another reason".
   - H1 undecided, or refuted only in its second part: "Speeds lower success. Whether a slower reaction is the reason is undecided."
4. An invalid stage gets no reading from the checks either. The numbers stay.
5. The report names the commits of all runs, and says so if they differ.
6. A review compared the script with this plan. What it found:
   - "Undecided" was said of H1 only. The report now gives a status of H2 too ("supported" if the interval of G(0) lies above -0.15), and says "undecided" for H4, and for harm unless H1 is supported. Then Section 3 asks for no word about harm.
   - A value exactly on a limit could miss it through rounding in the computer, for example a loss of exactly 10 points. It now counts as on the limit.
   - If the loss in check 2 is below 10 points, the report always says "less exact sight" (Section 2.6), not only together with H4.
   - If success cannot be read, the line about missing room for harm is left out, because Section 6 wants nothing said about harm.
   - "Near scenes" are those before step 10, as Section 4 says. The script had included step 10.
   - The script stops if check 2 stopped stage A. `run_checks.py` no longer overwrites a verdict.
   - `report.md` also shows what stood only in other files: the spread between trainings, the course of R, speed and way at step 5, offline measures, rank correlations and McNemar tests.

Order of work: the owner replaced "The agent stops and reports after each step" (Section 9) by three packages with one stop after each. Package 1 is this change, package 2 is R1.3 and R1.6, package 3 is R1.4, R1.5 and the evaluation in R1.7. What is done and how results are read does not change.

**2027-01-02, with the code of stage B (R1.6).** Known at this time: the results of check 1 and of check 2. Check 2 failed at 40 mm: 6 of 100 solved (limit 15), and O - N was 0.573 of 40 mm (limit 0.6). Stage A is therefore not started (Sections 2.6 and 6). No policy of stage B had been trained. No limit, interval or measure was changed. Section 5 leaves these points open, and they were settled as follows:

- **Swapped images.** The other scene is the next one in which the named object is of the same kind and lies at least 150 mm away. With another kind, the other images might not show the named object at all. Moves without such a scene are left out of this measure and counted: 1 of 100. Stage A takes any kind, because there the pose itself is swapped.
- **Loss of version b.** The place loss is the mean of the two cameras, not the sum. One head per camera reads the image tokens before they enter the transformer.
- **A break in a training.** The training goes on from the last checkpoint, and from there on with other random batches than the other versions. `starts.csv` in the folder of the run shows every break, and the report names it.
- **Comparison with the earlier 0 of 50.** The rules of the judge changed after `d51faed`: round objects are measured as circles, and moving an object that was not named ends the scene. So version (a) differs from that run in more than the two things that Section 5 names. Its result must not be read as the effect of these two alone.
