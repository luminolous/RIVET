# RIVET: design

This page describes the robot, its workbench and the software that moves it. For measurements, see the [results](results.md).

## Workbench

The robot stands at the back edge of a bench of 1600 × 700 mm, and the user sits at the front. The origin of all coordinates lies on the base axis at the height of the bench top. X points to the user's left, Y to the user and Z up. "Left" and "right" in a sentence mean the user's left and right.

```text
                 BACK EDGE
+------------------[BASE]------------------+
|  [LEFT BIN]                 [RIGHT BIN]  |
|                                          |
|   [SHELF]                   [TOOL RACK]  |
|               [WORK AREA]                |
|             [HAND-OVER ZONE]             |
+------------------------------------------+
                 FRONT / USER
```

The hand reaches a ring around the base, about 49% of the bench. We place objects 280 to 580 mm from the base axis, where the arm can reach them at each hand angle we tested.

![Map of the bench: the hand reaches a ring-shaped area around the robot base](images/reach_map.png)

Each kind of object has a home, and tidying brings it there. Three more objects, a marker pen, a ball bearing and a sensor board, stayed out of training and serve as a test.

| Object | Size | Home |
|---|---|---|
| Screwdriver | 190 mm long, handle Ø25 mm | Tool rack |
| Pliers | 160 × 45 × 14 mm | Tool rack |
| Hex key | 10 mm rod, 112 × 40 mm | Tool rack |
| Screw | M12 × 50 mm | Left bin |
| Nut | 24 mm wide, 13 mm high | Left bin |
| Circuit board | 100 × 50 mm, on 10 mm standoffs | Right bin |
| Enclosure | 120 × 50 × 40 mm | Right bin |
| Drinking glass | Ø70 × 100 mm | Shelf |
| Glass vial | Ø30 × 60 mm | Shelf |
| Coiled cable | Ring of Ø80 mm, 15 mm high | Shelf |

All shapes are rigid. The cable is one solid ring, and nothing fits into the glass, although it looks open.

## Arm

The arm has seven revolute joints. The first three axes meet at the shoulder and the last three at the wrist, with an upper arm of 320 mm and a forearm of 300 mm between them. Seven joints leave one degree of freedom over: the elbow can swing around an obstacle while the hand stays in place.

| Joint | Limit | Top speed | Peak torque |
|---|---|---|---|
| Shoulder yaw | ±170° | 90°/s | 12 Nm |
| Shoulder pitch | ±105° | 60°/s | 27 Nm |
| Upper-arm roll | ±170° | 90°/s | 12 Nm |
| Elbow pitch | ±130° | 90°/s | 12 Nm |
| Forearm roll | ±170° | 120°/s | 4 Nm |
| Wrist pitch | ±110° | 120°/s | 4 Nm |
| Wrist roll | ±175° | 120°/s | 4 Nm |

We sized the pitch and roll joints for a horizontal arm with a 0.5 kg payload and a safety factor of 1.8. Shoulder yaw and wrist roll carry no gravity load, so we gave them the size of their neighbours. The moving parts weigh 3.98 kg. We have not picked real motors, so treat speeds and torques as estimates.

## Hand

Three fingers stand 120° apart on a triangular palm and close toward its centre. Each finger has two driven joints and a rubber pad that runs down to the tip. Round objects up to 93 mm fit between the pads. For flat sides the limit is 67 mm, because one finger then works against two that stand at an angle.

The fingers are the only tool. The rounded tips get full contact from about 6 mm above the bench, so the robot cannot lift a washer or a bare circuit board off the bench.

The robot senses joint positions and speeds, the force on each fingertip, and the force and torque at the wrist. One camera looks between two fingers, and a second one hangs 1.35 m above the bench.

## Simulation

We exported meshes, masses and inertias from Fusion 360 and wrote the MuJoCo model by hand around them. Collision shapes are capsules, spheres, cylinders and boxes. `scripts/check_model.py` compares the model with the CAD data: the forward kinematics agree within 0.001 mm and the masses within 0.01 g.

Physics runs at 500 Hz. The model does not limit joint speed, so the controller does.

## Classical controller

The controller solves inverse kinematics with `mink` and plans long moves with RRT-Connect against MuJoCo's collision checks. It covers the last 10 cm to an object on a straight line. Each object has a grasp that we set by hand, and the touch sensors confirm it. If a grasp fails, the controller tries once more.

It reads exact object poses. That makes it a good teacher for the policy and a hard opponent in our tests.

![The controller tidies ten objects from the bench into bins, a tool rack and a shelf](images/tidy.gif)

Here the controller tidies all ten objects, at 8x speed.

## Learned policy

The policy decides ten times per second. It gets these inputs:

| Input | Form |
|---|---|
| Wrist camera | 128 × 128 px |
| Overhead camera | 192 × 128 px |
| Robot state | Joint positions and speeds, finger touch, wrist force and torque |
| Command | Task, kind of object and place |

One finder network per camera marks where objects of the named kind are. A tracker combines both views over time, so the robot remembers an object that its own arm hides. A transformer with 5.8 million parameters reads the result and predicts the next 16 hand poses and finger angles. We trained it by behaviour cloning.

Sorting and tidying consist of single-object moves. A small planner picks the nearest object that is not in its place yet, names a free spot for it, and starts the next move when the hand has let go.

Raw predictions would make the arm jerk. The policy averages overlapping predictions, the environment interpolates between two decisions, and a limiter caps joint speed and acceleration.

Recorded object poses served as labels for the finder networks. They are no input of the policy, in training or at run time.

## Language

A frozen sentence encoder turns the sentence into one vector for the whole and one for each word. Five small networks read the task from the first and the object and bin from the others, and we average their answers. We need the word vectors because a reader with sentence vectors alone swapped "left" and "right" in our trials.

Before that step, a spelling correction repairs typing mistakes. Below a confidence of 0.5 the reader refuses, and the arm stays where it is.

The scene continues from one command to the next. A fixed motion returns the arm to its start pose in between. An object in the hand-over zone stays there until you ask for another one.

## How we judge a scene

A scene counts as solved when each named object rests in its place and no other object has moved more than 5 mm. A collision, an object that tips over or falls, a joint above its speed limit or a timeout makes it a failure. The judge looks at the final object poses and at all contacts, and ignores what the robot reports.

The policy and the controller get the same scenes. Seeds and sentences of a test never appear in training, and we use each test once.
