# RIVET — Fusion 360 Design Specification (M0)

Companion to `RIVET_concept.md`. This document defines **exactly what to model in Fusion 360** for milestone M0 (Fusion design → URDF), and provides **ready-to-use, stage-by-stage prompts** for the AI assistant connected to the Fusion MCP.

| | |
|---|---|
| **Scope** | Robot (rail, carriage, 6-DOF arm, gripper, flange) + exchangeable tools (suction, magnet, camera head) |
| **Not in Fusion** | Workbench, pegboard, tool dock, fixture, objects. These are built directly in Gazebo as SDF primitives |
| **Detail level** | Functional / simple geometry. Aesthetics come later |
| **Prompt style** | One prompt per subassembly, with a validation checkpoint after each stage |

---

## Table of Contents

1. [How to Use This Document](#1-how-to-use-this-document)
2. [Global Conventions](#2-global-conventions)
3. [Design Structure](#3-design-structure)
4. [Zero Pose and Key Coordinates](#4-zero-pose-and-key-coordinates)
5. [Component Specifications](#5-component-specifications)
6. [Joint Specification](#6-joint-specification)
7. [Materials and Mass Targets](#7-materials-and-mass-targets)
8. [Tools (Separate Designs)](#8-tools-separate-designs)
9. [Stage-by-Stage Prompts](#9-stage-by-stage-prompts)
10. [Export to URDF](#10-export-to-urdf)
11. [Post-Export Validation](#11-post-export-validation)
12. [Common Failure Modes](#12-common-failure-modes)

---

## 1. How to Use This Document

1. Read Sections 2–8 once. They are the **source of truth** for every dimension, name and joint.
2. Run the prompts in Section 9 **in order**, one stage at a time.
3. After every stage, do the **checkpoint** listed under that prompt before moving on. Fixing a wrong joint origin at stage 2 takes a minute; fixing it after stage 6 can mean rebuilding half the arm.
4. Save a Fusion version after each stage that passes its checkpoint (e.g., `RIVET_v0.2_turret`).
5. If the AI assistant deviates (wrong names, wrong axes, merged bodies), correct it immediately with a short follow-up prompt that quotes the relevant section of this document.

---

## 2. Global Conventions

These conventions must hold in **every** stage. Stage 0 states them to the assistant once, and every later prompt refers back to them.

| Item | Convention |
|---|---|
| Units | Millimetres in Fusion (export converts to metres) |
| World origin | Left end of the rail, at bench-top level, on the rail centreline |
| +X | Along the rail, left → right (as seen by the user) |
| +Y | From the back of the bench toward the user (front) |
| +Z | Up |
| Bench top | Plane Z = 0 (the bench itself is **not** modelled) |
| Zero pose | Carriage at the left end of travel; arm pointing **straight up** (all revolute joints at 0°) |
| Positive rotation | Pitch joints (J2, J3, J5): positive angle tilts the arm **toward the user (+Y)** |
| Naming | `snake_case`, exactly as in Section 3 |
| Bodies vs components | Every link is its own **component**. No loose bodies at the top level |
| Joints | Fusion **Joints** (Revolute / Slider). No rigid groups between moving links |
| Design history | Parametric (timeline on), so key lengths can be changed later |

### 2.1 User Parameters

Create these as Fusion **User Parameters** (Modify → Change Parameters) in Stage 0, and reference them in sketches. This enables the arm-length sensitivity study from the concept document.

| Parameter | Value | Meaning |
|---|---|---|
| `rail_length` | 1400 mm | Rail extrusion length |
| `rail_section` | 40 mm | Square profile size of the rail |
| `carriage_travel` | 1280 mm | Usable J0 travel |
| `shoulder_height` | 145 mm | Z of the J2 axis above bench top (zero pose) |
| `upper_arm_len` | 280 mm | J2 axis → J3 axis |
| `forearm_len` | 250 mm | J3 axis → wrist centre |
| `wrist_to_flange` | 60 mm | Wrist centre → flange face |
| `flange_dia` | 50 mm | Flange outer diameter |
| `gripper_stroke` | 40 mm | Travel per finger |
| `wall` | 3 mm | Shell thickness for hollow links |

---

## 3. Design Structure

### 3.1 Robot Design (`RIVET_robot`)

```
RIVET_robot (root)
└── base_link              ← the rail (fixed to world). Named base_link for exporter compatibility
    └── carriage           ← J0 slider
        └── turret         ← J1 revolute (yaw)
            └── upper_arm  ← J2 revolute (shoulder pitch)
                └── forearm    ← J3 revolute (elbow pitch)
                    └── wrist_1    ← J4 revolute (wrist roll)
                        └── wrist_2    ← J5 revolute (wrist pitch)
                            └── flange     ← J6 revolute (wrist roll)
                                └── gripper_base   ← rigid joint to flange
                                    ├── finger_left    ← slider
                                    └── finger_right   ← slider
```

- **`base_link`** is the rail assembly (profile + end blocks). Most fusion2urdf variants require the root link to be named `base_link`. The concept document calls it `rail_base`; they are the same link.
- **Ground** `base_link` in Fusion (right-click → Ground) so nothing else can move it.
- `gripper_base` is joined to `flange` with a **Rigid** joint (exported as a fixed joint). Keeping it as a separate component makes it easy to swap gripper designs later.

### 3.2 Tool Designs (separate files)

Each exchangeable tool is a **separate Fusion design** (and later a separate URDF/SDF model), because in simulation it is an independent object that gets attached and detached:

```
RIVET_tool_suction   → tool_suction  (single component, or grip_block + body rigidly joined)
RIVET_tool_magnet    → tool_magnet
RIVET_tool_camera    → tool_camera
```

---

## 4. Zero Pose and Key Coordinates

All coordinates in mm, world frame, **zero pose** (q = 0 for every joint).

| Point | X | Y | Z | Notes |
|---|---|---|---|---|
| World origin | 0 | 0 | 0 | Left rail end, bench top, rail centreline |
| Rail top surface | 0 → 1400 | 0 | 40 | 40 × 40 profile resting on the bench |
| Carriage centre (q0 = 0) | 60 | 0 | 52.5 | Carriage is 120 mm long in X |
| **J0 axis** | — | — | — | Direction +X; origin at carriage centre |
| Carriage top | — | — | 65 | |
| **J1 axis** | 60 | 0 | 65 → up | Direction +Z, through carriage centre |
| **J2 axis** | 60 | 0 | 145 | Direction −X (positive = tilt toward +Y) |
| **J3 axis** | 60 | 0 | 425 | `shoulder_height + upper_arm_len`; direction −X |
| **J4 axis** | 60 | 0 | 615 | Origin at forearm/wrist_1 interface; direction +Z (along forearm) |
| **Wrist centre** | 60 | 0 | 675 | `425 + forearm_len`. J4, J5 and J6 axes all pass through here |
| **J5 axis** | 60 | 0 | 675 | Direction −X |
| **J6 axis** | 60 | 0 | 675 | Direction +Z |
| Flange face | 60 | 0 | 735 | `wrist centre + wrist_to_flange` |
| Gripper TCP (fingertip centre) | 60 | 0 | 805 | 70 mm beyond the flange face |

**Reach check:** J2 axis → TCP = 280 + 250 + 60 + 70 = **660 mm** (fully stretched). Effective working reach for top-down grasps is ~600 mm, which covers the bench depth (700 mm) minus the hand-over strip, as required by the concept.

---

## 5. Component Specifications

All links are **hollow** (shell with `wall` = 3 mm) unless stated otherwise, so their mass stays realistic. Each joint location gets a simple **motor dummy** (a solid cylinder) inside the housing so the mass sits where a real actuator would be.

### 5.1 `base_link` (rail)

| Feature | Spec |
|---|---|
| Rail profile | 40 × 40 mm square tube, length `rail_length` (1400), from X = 0 to X = 1400, centred on Y = 0, bottom at Z = 0 |
| End blocks | Two blocks 30 (X) × 60 (Y) × 50 (Z) at each end, outside the rail ends (X = −30…0 and X = 1400…1430), acting as end stops |
| Belt cover (cosmetic) | Optional thin strip on the back side (−Y) of the profile |

### 5.2 `carriage` (J0)

| Feature | Spec |
|---|---|
| Linear block | 120 (X) × 60 (Y) × 25 (Z), Z = 25 → 50, straddling the top 15 mm of the rail via an inner channel 40 (Y) × 15 (Z) |
| Top plate | 120 (X) × 100 (Y) × 15 (Z), Z = 50 → 65; top face at Z = 65 |
| J0 drive dummy | Cylinder Ø40 × 50 on the back side (−Y) of the plate |
| Range | X centre from 60 to 1340 (travel 0 → 1280 mm) |

### 5.3 `turret` (J1)

| Feature | Spec |
|---|---|
| Base drum | Cylinder Ø100 × 40, axis +Z, centred on the J1 axis, sitting on the carriage top (Z = 65 → 105) |
| Shoulder clevis | Two vertical side plates (fork) rising from the drum, 12 mm thick each, spaced to receive the upper arm hub (inner gap 72 mm along X), reaching above the J2 axis (Z = 145) |
| Shoulder motor dummy | Cylinder Ø60 × 40 on the outer side of one clevis plate, coaxial with J2 |
| J1 motor dummy | Cylinder Ø60 × 30 inside the drum, coaxial with J1 |

### 5.4 `upper_arm` (J2 → J3)

| Feature | Spec |
|---|---|
| Lower hub | Cylinder Ø70 × 70 (along X), coaxial with J2, fitting inside the shoulder clevis |
| Beam | Rounded rectangle section 50 (Y) × 40 (X), hollow, from the lower hub to the upper fork, along +Z |
| Upper end (elbow clevis) | Fork with two side plates 10 mm thick, inner gap 62 mm, coaxial with J3 at Z = 425 |
| Elbow motor dummy | Cylinder Ø55 × 35 on the outer side of one elbow clevis plate, coaxial with J3 |
| Length | J2 axis → J3 axis = `upper_arm_len` (280) |

### 5.5 `forearm` (J3 → J4 interface)

| Feature | Spec |
|---|---|
| Elbow hub | Cylinder Ø60 × 60 (along X), coaxial with J3, fitting inside the elbow clevis |
| Beam | Rounded rectangle section 40 (Y) × 35 (X), hollow, tapering slightly toward the wrist, along +Z |
| Wrist interface | Round face Ø50 at Z = 615, perpendicular to Z. This is where J4 sits |
| J4 motor dummy | Cylinder Ø40 × 40 inside the beam end, coaxial with J4 |

### 5.6 `wrist_1` (J4 roll → J5 pitch)

| Feature | Spec |
|---|---|
| Lower collar | Cylinder Ø50 × 20, coaxial with J4 (+Z), from Z = 615 to Z = 635 |
| Yoke | U-shaped fork rising from the collar, two side plates 8 mm thick, inner gap 46 mm along X, holding the J5 axis at Z = 675 |
| J5 motor dummy | Cylinder Ø35 × 25 on the outer side of one yoke plate, coaxial with J5 |

### 5.7 `wrist_2` (J5 pitch → J6 roll)

| Feature | Spec |
|---|---|
| Hub | Cylinder Ø40 × 44 (along X), coaxial with J5, inside the wrist_1 yoke |
| Neck | Cylinder Ø40 rising along +Z from the hub to Z = 725 |
| J6 motor dummy | Cylinder Ø30 × 25 inside the neck, coaxial with J6 |

**Critical:** the J4 axis, the J5 axis and the J6 axis must intersect at the wrist centre (60, 0, 675). Verify this explicitly at the Stage 4 checkpoint.

### 5.8 `flange` (J6)

| Feature | Spec |
|---|---|
| Disc | Ø`flange_dia` (50) × 10, coaxial with J6, from Z = 725 to Z = 735 (flange face) |
| Alignment pin holes | 2 × Ø4 holes, 6 mm deep, on a Ø40 bolt circle, 180° apart along the X direction |
| Mounting holes | 4 × Ø3.4 (M3 clearance) on a Ø40 bolt circle, 45° offset from the pin holes |
| Centre bore | Ø10 through (cable pass-through, cosmetic) |

### 5.9 `gripper_base`

| Feature | Spec |
|---|---|
| Body | Box 120 (X) × 40 (Y) × 35 (Z), X = 0 → 120, bottom face mating with the flange face (Z = 735 → 770), centred on J6. Wide enough that both fingers stay above the body at full stroke |
| Finger guide | Slot or rail along X on the far (+Z) face, length 120 |
| Gripper motor dummy | Cylinder Ø25 × 30 inside the body |
| Joint to flange | **Rigid** |

### 5.10 `finger_left` / `finger_right`

| Feature | Spec |
|---|---|
| Finger | Box 12 (X) × 20 (Y) × 50 (Z), extending from the gripper body face (Z = 770) to Z = 820 |
| Fingertip pad | 2 mm rubber pad on the inner face, distal 25 mm of the finger (Z = 795 → 820); the pad surface is the contact face. The V-groove (2 mm deep from the pad surface) cuts through it |
| Inner face V-groove | Shallow 90° V-groove (2 mm deep) along Y on each inner face, centred 15 mm from the tip, so the fingers can centre a tool grip block |
| Fully open | Pad surfaces 80 mm apart (±40 mm from J6 axis) |
| Fully closed | Pad surfaces touching (0 mm apart) |
| Motion | Slider along X, `gripper_stroke` (40 mm) each, **mirrored** (left moves −X when right moves +X) |
| TCP | Midpoint between fingertips, 15 mm from the tip → Z = 805 |

---

## 6. Joint Specification

| Joint | Fusion type | Parent → Child | Origin (zero pose, mm) | Axis | Limits | Zero position |
|---|---|---|---|---|---|---|
| `rail_joint` (J0) | Slider | `base_link` → `carriage` | (60, 0, 52.5) | +X | 0 → 1280 mm | Carriage at left end |
| `base_yaw_joint` (J1) | Revolute | `carriage` → `turret` | (60, 0, 65) | +Z | −170° → +170° | Clevis plates parallel to Y-Z plane (arm swings in Y-Z) |
| `shoulder_joint` (J2) | Revolute | `turret` → `upper_arm` | (60, 0, 145) | −X | −90° → +105° (measured collision onset ≈ +105.66°) | Upper arm vertical |
| `elbow_joint` (J3) | Revolute | `upper_arm` → `forearm` | (60, 0, 425) | −X | −120° → +120° (measured collision-free limit ≈ ±122.6°) | Forearm collinear with upper arm |
| `wrist_roll_1_joint` (J4) | Revolute | `forearm` → `wrist_1` | (60, 0, 615) | +Z | −180° → +180° | Yoke plates parallel to Y-Z plane |
| `wrist_pitch_joint` (J5) | Revolute | `wrist_1` → `wrist_2` | (60, 0, 675) | −X | −120° → +120° | Neck vertical |
| `wrist_roll_2_joint` (J6) | Revolute | `wrist_2` → `flange` | (60, 0, 675) | +Z | −180° → +180° | Pin holes along X |
| `gripper_mount` | Rigid | `flange` → `gripper_base` | (60, 0, 735) | — | — | — |
| `finger_left_joint` | Slider | `gripper_base` → `finger_left` | (60, 0, 770) | −X | 0 → 40 mm | Fingers closed |
| `finger_right_joint` | Slider | `gripper_base` → `finger_right` | (60, 0, 770) | +X | 0 → 40 mm | Fingers closed |

Notes:
- The axis directions (−X for pitch joints) are chosen so that a **positive** angle tilts the arm **toward the user**. If the exporter or Fusion flips a direction, fix it in the xacro afterward rather than redesigning, but write it down.
- `finger_right_joint` will be declared a **mimic** of `finger_left_joint` in the xacro. Fusion does not need to know about the mimic relationship.
- J4 is placed at the forearm/wrist_1 interface (Z = 615) rather than at the wrist centre. That is fine: a roll joint's origin can be anywhere along its axis. What matters is that the axis passes through the wrist centre.
- **Limits must be entered in Fusion** (joint → Edit → Motion limits) so they carry over to the export.

---

## 7. Materials and Mass Targets

### 7.1 Materials

| Part | Fusion material |
|---|---|
| Rail profile, end blocks | Aluminium 6061 |
| Carriage, turret, link shells, wrist parts, flange | Aluminium 6061 |
| Gripper body, fingers | ABS Plastic |
| Fingertip pads | Rubber |
| Motor dummies | Steel (or a custom material, see 7.3) |

### 7.2 Mass Targets (per component, including its motor dummies)

| Component | Target | Acceptable range |
|---|---|---|
| `base_link` | Not critical (fixed) | — |
| `carriage` | 0.6 kg | 0.45–0.75 kg |
| `turret` | 0.6 kg | 0.45–0.75 kg |
| `upper_arm` | 0.6 kg | 0.45–0.75 kg |
| `forearm` | 0.5 kg | 0.4–0.6 kg |
| `wrist_1` + `wrist_2` + `flange` | 0.4 kg total | 0.3–0.5 kg |
| `gripper_base` + fingers | 0.25 kg total | 0.2–0.3 kg |
| **Moving mass on rail** | **~3 kg** | 2.5–3.5 kg |

Check each with right-click → **Properties** in Fusion.

### 7.3 If a Mass Is Off Target

1. First adjust the **motor dummy** size or material. That keeps the link geometry unchanged.
2. If that is not enough, adjust `wall` thickness for that link.
3. As a last resort, create a **custom material** (copy Aluminium, change only the density) for the motor dummy. Note it in the design so the reason is clear later.

Do not leave links solid aluminium: a solid 280 mm beam weighs several times the target and will make the simulation sluggish and the torque estimates wrong.

---

## 8. Tools (Separate Designs)

Per design decision D1, the parallel gripper is permanent, and passive tools are **mounted by gripping a standard grip block** (grasp-to-mount). In simulation, a `DetachableJoint` locks the tool to the gripper once the fingers close on the block.

### 8.1 Standard Grip Block (shared by all tools)

| Feature | Spec |
|---|---|
| Block | 30 (X) × 20 (Y) × 25 (Z), aluminium |
| Gripping faces | The two X faces (±15 mm), each with a 90° V-ridge along Y matching the finger V-groove |
| Fully gripped finger opening | 30 mm (fingers at 15 mm each from centre) |
| Top locating feature | Two Ø4 × 4 mm pins on the top face (cosmetic only; they do not need to touch the gripper body). When gripped, the block sits within the finger pad zone: block top at Z = 795, block bottom at Z = 820 in the robot zero pose |
| Tool frame origin | Centre of the block's top face; +Z pointing **away** from the gripper (along the tool axis) |
| Dock feature | A 3 mm flange lip around the block's bottom edge, so the tool can rest in a dock slot |

### 8.2 `tool_suction`

| Feature | Spec |
|---|---|
| Grip block | Standard (8.1) |
| Shaft | Cylinder Ø12 × 50 below the block, along the tool axis |
| Suction cup | Truncated cone, Ø12 → Ø24, height 10, rubber, at the end of the shaft |
| TCP | Centre of the cup's contact face (85 mm from the block's top face) |
| Expected mass | ~0.066 kg (follows from geometry and materials; no adjustment) |

### 8.3 `tool_magnet`

| Feature | Spec |
|---|---|
| Grip block | Standard (8.1) |
| Body | Cylinder Ø25 × 35 below the block |
| Magnet face | Ø25 × 5 disc at the end, steel |
| TCP | Centre of the magnet face (65 mm from the block's top face) |
| Expected mass | ~0.11 kg (follows from geometry and materials; no adjustment) |

### 8.4 `tool_camera`

| Feature | Spec |
|---|---|
| Grip block | Standard (8.1) |
| Housing | Box 40 × 40 × 30 below the block |
| Lens | Cylinder Ø16 × 8 on the bottom face, centred, along the tool axis |
| Camera frame | Origin at the lens front face centre; optical axis = tool +Z (pointing away from the gripper, i.e. downward in a top-down pose) |
| Camera properties (for SDF, not Fusion) | 1280 × 960 px, ~60° HFOV (decision D9) |
| Expected mass | ~0.10 kg (follows from geometry and materials; no adjustment) |

**Tool mass rule:** tool masses are not tuned; they follow from the specified geometry and materials. Acceptance: each tool ≤ 0.20 kg.

**Payload check:** heaviest tool (~0.11 kg) + typical object (≤0.3 kg) ≈ 0.41 kg, within the 0.5 kg rated payload.

---

## 9. Stage-by-Stage Prompts

Each prompt is written to be pasted as-is into the AI assistant connected to the Fusion MCP. Prompts are in English for precision. Every prompt ends with a request for a **report**, so you can check the result without inspecting every feature manually.

---

### Stage 0 — Project setup and conventions

```text
We are designing a robot called RIVET in Fusion 360, step by step. Do not model anything yet in this step. Only set up the design.

1. Create a new design named "RIVET_robot". Keep design history (parametric timeline) on. Units: millimetres.

2. Create these User Parameters exactly:
   rail_length = 1400 mm
   rail_section = 40 mm
   carriage_travel = 1280 mm
   shoulder_height = 145 mm
   upper_arm_len = 280 mm
   forearm_len = 250 mm
   wrist_to_flange = 60 mm
   flange_dia = 50 mm
   gripper_stroke = 40 mm
   wall = 3 mm

3. Conventions for ALL following steps (remember these):
   - World origin = left end of the rail, at bench-top level (Z = 0), on the rail centreline (Y = 0).
   - +X runs along the rail from left to right. +Y points toward the user (front of the bench). +Z is up.
   - Every robot link must be its own component (never loose bodies at the root). Names are snake_case exactly as I give them.
   - Moving parts are connected with Fusion Joints (Revolute or Slider), never rigid groups.
   - Joint origins must lie exactly on the rotation axis I specify.
   - Use simple geometry only (extrude, revolve, shell, fillet). No cosmetic detail.
   - Reference the user parameters in sketches wherever a dimension matches one.

4. Report back: the list of user parameters you created with their values, and confirm the design units and axis orientation.
```

**Checkpoint 0**
- [ ] All 10 user parameters exist with the right values.
- [ ] Units are mm.

---

### Stage 1 — Rail (`base_link`) and carriage (J0)

```text
Step 1 of RIVET: the rail and the carriage. Follow the conventions from step 0.

A) Component "base_link" (the rail, this is the fixed root link):
   - A 40 x 40 mm square aluminium tube (use rail_section), length rail_length (1400 mm), running along +X from X = 0 to X = 1400, centred on Y = 0, bottom face at Z = 0. Shell it with wall thickness 'wall'.
   - Two end-stop blocks, each 30 (X) x 60 (Y) x 50 (Z) mm, one just outside each rail end (X from -30 to 0 and from 1400 to 1430), centred on Y = 0, bottom at Z = 0.
   - Material: Aluminium 6061.
   - Ground this component.

B) Component "carriage":
   - A linear block 120 (X) x 60 (Y) x 25 (Z) mm from Z = 25 to Z = 50, centred at X = 60, Y = 0, with an inner channel 40 mm wide (Y) and 15 mm deep so it straddles the top 15 mm of the rail.
   - A top plate 120 (X) x 100 (Y) x 15 (Z) mm from Z = 50 to Z = 65, centred on the same X/Y.
   - A motor dummy: solid steel cylinder diameter 40 mm, length 50 mm, axis along X, attached to the back side (-Y) of the top plate.
   - Shell the plate and block where it makes sense; keep the motor dummy solid.
   - Materials: Aluminium 6061 for plate and block, Steel for the motor dummy.

C) Joint "rail_joint": Slider joint between base_link (parent) and carriage (child).
   - Origin at (60, 0, 52.5), direction +X.
   - Motion limits: 0 mm minimum, 1280 mm maximum (carriage_travel). Current position 0.

D) Report back: component names, the joint name, type, origin, direction and limits, and the mass of "carriage" (from Properties).
```

**Checkpoint 1**
- [ ] Two components, `base_link` (grounded) and `carriage`.
- [ ] Dragging `rail_joint` moves the carriage only along X, from X = 60 to X = 1340.
- [ ] Carriage mass ≈ 0.6 kg (0.45–0.75 kg).

---

### Stage 2 — Turret (J1) and shoulder clevis

```text
Step 2 of RIVET: the turret (base yaw). Keep everything from step 1 unchanged.

A) Component "turret":
   - Base drum: cylinder diameter 100 mm, height 40 mm, axis +Z, centred at X = 60, Y = 0, from Z = 65 to Z = 105 (sitting on the carriage top).
   - Shoulder clevis: two vertical side plates rising from the drum, each 12 mm thick in X, with an inner gap of 72 mm along X between them (centred on X = 60). The plates extend in Y about 70 mm and reach up to about Z = 180, so that a horizontal shoulder axis at Z = 145 (shoulder_height) passes through both plates. Put a 20 mm diameter bore through both plates on that axis.
   - Shoulder motor dummy: solid steel cylinder diameter 60 mm, length 40 mm, coaxial with the shoulder axis (along X), attached to the outer face of the +X clevis plate.
   - J1 motor dummy: solid steel cylinder diameter 60 mm, length 30 mm, inside the drum, coaxial with the vertical axis through (60, 0).
   - Shell the drum (wall). Materials: Aluminium 6061 except motor dummies (Steel).

B) Joint "base_yaw_joint": Revolute between carriage (parent) and turret (child).
   - Origin at (60, 0, 65), axis +Z.
   - Limits: -170 deg to +170 deg. Current angle 0, with the clevis plates parallel to the Y-Z plane (the shoulder axis is along X at angle 0).

C) Report back: joint name, type, origin, axis, limits, the exact coordinates where the shoulder axis passes through the clevis, and the mass of "turret".
```

**Checkpoint 2**
- [ ] Turret rotates about the vertical axis through the carriage centre and moves with the carriage along the rail.
- [ ] The shoulder bore centre is at (60, 0, 145) at angle 0.
- [ ] Turret mass ≈ 0.6 kg.

---

### Stage 3 — Upper arm (J2) and forearm (J3)

```text
Step 3 of RIVET: upper arm and forearm. In the zero pose the arm points straight up (+Z).

A) Component "upper_arm":
   - Lower hub: cylinder diameter 70 mm, length 70 mm along X, coaxial with the shoulder axis through (60, 0, 145), fitting inside the turret clevis gap (72 mm).
   - Beam: hollow rounded-rectangle section 50 mm (Y) x 40 mm (X), running straight up along +Z from the lower hub to the elbow.
   - Elbow clevis at the top: two side plates 10 mm thick in X, inner gap 62 mm along X centred on X = 60, carrying a horizontal elbow axis along X at Z = 425 (= shoulder_height + upper_arm_len). Put a 16 mm bore through both plates on that axis.
   - Elbow motor dummy: solid steel cylinder diameter 55 mm, length 35 mm, coaxial with the elbow axis, on the outer face of the +X elbow clevis plate.
   - Shell the beam with 'wall'. Distance shoulder axis to elbow axis must be exactly upper_arm_len.

B) Component "forearm":
   - Elbow hub: cylinder diameter 60 mm, length 60 mm along X, coaxial with the elbow axis through (60, 0, 425), fitting inside the elbow clevis gap.
   - Beam: hollow rounded-rectangle section 40 mm (Y) x 35 mm (X), slightly tapering, running straight up along +Z from the elbow hub to a flat round end face of diameter 50 mm at Z = 615. This face is perpendicular to Z and centred on (60, 0).
   - J4 motor dummy: solid steel cylinder diameter 40 mm, length 40 mm, inside the top end of the beam, coaxial with the vertical axis through (60, 0).
   - Shell the beam with 'wall'.

C) Joints:
   - "shoulder_joint": Revolute, turret (parent) -> upper_arm (child). Origin (60, 0, 145). Axis -X (so that a positive angle tilts the arm toward +Y, the user). Limits -90 deg to +110 deg. Zero = upper arm vertical.
   - "elbow_joint": Revolute, upper_arm (parent) -> forearm (child). Origin (60, 0, 425). Axis -X. Limits -150 deg to +150 deg. Zero = forearm collinear with upper arm (vertical).

D) Materials: Aluminium 6061 for links, Steel for motor dummies.

E) Report back: both joints (type, origin, axis, limits), the measured distance between shoulder and elbow axes, the Z of the forearm end face, and the masses of upper_arm and forearm.
```

**Checkpoint 3**
- [ ] Shoulder → elbow axis distance = 280 mm exactly.
- [ ] Forearm end face at Z = 615.
- [ ] Positive `shoulder_joint` angle tilts the arm toward +Y (toward the user). Same for `elbow_joint`.
- [ ] Upper arm and forearm do not collide at the elbow over most of the ±150° range (some collision near the extremes is acceptable; note the actual collision-free range).
- [ ] Masses ≈ 0.6 kg (upper arm) and ≈ 0.5 kg (forearm).

---

### Stage 4 — Spherical wrist (J4, J5, J6) and flange

```text
Step 4 of RIVET: the spherical wrist and the tool flange. The three wrist axes MUST intersect at one point, the wrist centre, at (60, 0, 675).

A) Component "wrist_1" (wrist roll, J4):
   - Lower collar: cylinder diameter 50 mm, height 20 mm, axis +Z, centred on (60, 0), from Z = 615 to Z = 635, sitting on the forearm end face.
   - Yoke: U-shaped fork rising from the collar, two side plates 8 mm thick in X, inner gap 46 mm along X centred on X = 60, carrying a horizontal axis along X through (60, 0, 675). Bore 12 mm through both plates on that axis.
   - J5 motor dummy: solid steel cylinder diameter 35 mm, length 25 mm, coaxial with that horizontal axis, on the outer face of the +X yoke plate.

B) Component "wrist_2" (wrist pitch, J5):
   - Hub: cylinder diameter 40 mm, length 44 mm along X, coaxial with the axis through (60, 0, 675), fitting inside the wrist_1 yoke gap.
   - Neck: cylinder diameter 40 mm rising along +Z from the hub centre up to Z = 725, coaxial with the vertical axis through (60, 0).
   - J6 motor dummy: solid steel cylinder diameter 30 mm, length 25 mm, inside the neck, coaxial with the vertical axis.

C) Component "flange" (wrist roll, J6):
   - Disc: diameter flange_dia (50 mm), thickness 10 mm, axis +Z, centred on (60, 0), from Z = 725 to Z = 735. The top face at Z = 735 is the flange face.
   - Two alignment pin holes, diameter 4 mm, 6 mm deep, on a 40 mm bolt circle, 180 deg apart, located along the X direction.
   - Four M3 clearance holes (diameter 3.4 mm, through) on the same 40 mm bolt circle, offset 45 deg from the pin holes.
   - Centre bore diameter 10 mm, through.

D) Joints:
   - "wrist_roll_1_joint": Revolute, forearm (parent) -> wrist_1 (child). Origin (60, 0, 615). Axis +Z. Limits -180 deg to +180 deg.
   - "wrist_pitch_joint": Revolute, wrist_1 (parent) -> wrist_2 (child). Origin (60, 0, 675). Axis -X. Limits -120 deg to +120 deg. Zero = neck vertical.
   - "wrist_roll_2_joint": Revolute, wrist_2 (parent) -> flange (child). Origin (60, 0, 675). Axis +Z. Limits -180 deg to +180 deg. Zero = pin holes along X.

E) Materials: Aluminium 6061 for all three components, Steel for motor dummies.

F) Report back: all three joints (type, origin, axis, limits), and confirm explicitly that the axes of wrist_roll_1_joint, wrist_pitch_joint and wrist_roll_2_joint all pass through (60, 0, 675). Also report the Z of the flange face and the combined mass of wrist_1 + wrist_2 + flange.
```

**Checkpoint 4**
- [ ] All three wrist axes pass through (60, 0, 675). Test: rotate J5 to 90°, then rotate J4 and J6. The flange centre should stay on a sphere around the wrist centre, and the wrist centre itself should not move.
- [ ] Flange face at Z = 735 in the zero pose.
- [ ] Combined wrist mass ≈ 0.4 kg.

---

### Stage 5 — Gripper

```text
Step 5 of RIVET: the parallel gripper, permanently mounted on the flange.

A) Component "gripper_base":
   - Body: box 120 (X) x 40 (Y) x 35 (Z) mm, centred on (60, 0) (X = 0 to 120), bottom face on the flange face (Z = 735), top face at Z = 770.
   - A guide slot along X on the top face, 120 mm long, for the fingers.
   - Motor dummy: solid steel cylinder diameter 25 mm, length 30 mm, inside the body.
   - Material: ABS Plastic (motor dummy Steel).

B) Components "finger_left" and "finger_right":
   - Each finger: box 12 (X) x 20 (Y) x 50 (Z) mm, extending from Z = 770 to Z = 820.
   - In the closed position the pad surfaces of the two fingers touch at X = 60 (finger_left on the -X side, finger_right on the +X side).
   - On each inner face: a shallow 90 deg V-groove, 2 mm deep, running along Y, centred 15 mm below the fingertip (at Z = 805).
   - A 2 mm rubber pad on the distal 25 mm of each inner face (Z = 795 to 820, material Rubber); the V-groove (2 mm deep from the pad surface) cuts through it. The pad surface is the contact face.
   - Material: ABS Plastic.

C) Joints:
   - "gripper_mount": Rigid joint, flange (parent) -> gripper_base (child), at (60, 0, 735).
   - "finger_left_joint": Slider, gripper_base (parent) -> finger_left (child). Origin (60, 0, 770). Direction -X. Limits 0 to 40 mm (gripper_stroke). Zero = closed.
   - "finger_right_joint": Slider, gripper_base (parent) -> finger_right (child). Origin (60, 0, 770). Direction +X. Limits 0 to 40 mm. Zero = closed.

D) Report back: all three joints, the finger gap at 40 mm opening (should be 80 mm), the Z of the fingertip V-groove centre (TCP, should be 805), and the combined mass of gripper_base + both fingers.
```

**Checkpoint 5**
- [ ] Both fingers open symmetrically to an 80 mm gap.
- [ ] TCP (V-groove centre, midway between fingers) at (60, 0, 805).
- [ ] Gripper total mass ≈ 0.25 kg.
- [ ] **Full-robot check:** moving mass on the rail (carriage → fingers) ≈ 3 kg.

---

### Stage 6 — Tools (three separate designs)

Run this prompt three times, once per tool, replacing the bracketed block. Each tool is a **new design**, not part of `RIVET_robot`.

```text
Create a NEW, separate Fusion design for a RIVET exchangeable tool. Units mm, parametric timeline on.

Local frame of the tool: origin at the centre of the top face of the grip block; +Z points AWAY from the gripper, along the tool axis (in use, the tool hangs below the gripper fingers).

1) Standard grip block (identical for every tool):
   - Box 30 (X) x 20 (Y) x 25 (Z) mm, aluminium, top face at Z = 0, extending to Z = 25.
   - On each X face (at X = -15 and X = +15): a 90 deg V-ridge running along Y, 2 mm high, centred at Z = 10, matching a 2 mm V-groove in the gripper fingers.
   - Two locating pins diameter 4 mm, height 4 mm, on the top face, at X = -8 and X = +8, Y = 0.
   - A 3 mm lip (flange) around the bottom edge of the block (extends 3 mm outward on all sides, 3 mm thick) so the tool can rest in a dock slot.

2) Tool body:
   [PASTE ONE OF THE TOOL BODIES BELOW]

3) Make the grip block and the tool body one component named as specified, OR two components joined by a Rigid joint. No moving joints.

4) Report back: component name(s), total mass, and the coordinates of the TCP (and camera frame, if any) in the tool's local frame.
```

**Tool body — suction**
```text
   Design name: RIVET_tool_suction. Component name: tool_suction.
   - Shaft: cylinder diameter 12 mm, length 50 mm, along +Z from the bottom of the grip block (Z = 25 to Z = 75).
   - Suction cup: truncated cone from diameter 12 mm to diameter 24 mm, height 10 mm (Z = 75 to Z = 85), material Rubber.
   - TCP: centre of the cup's contact face, at (0, 0, 85).
   - Target mass about 0.12 kg.
```

**Tool body — magnet**
```text
   Design name: RIVET_tool_magnet. Component name: tool_magnet.
   - Body: cylinder diameter 25 mm, length 35 mm, along +Z from the bottom of the grip block (Z = 25 to Z = 60), aluminium.
   - Magnet face: disc diameter 25 mm, thickness 5 mm (Z = 60 to Z = 65), steel.
   - TCP: centre of the magnet face, at (0, 0, 65).
   - Target mass about 0.18 kg.
```

**Tool body — camera head**
```text
   Design name: RIVET_tool_camera. Component name: tool_camera.
   - Housing: box 40 x 40 x 30 mm, centred on the tool axis, from the bottom of the grip block (Z = 25 to Z = 55), ABS Plastic.
   - Lens: cylinder diameter 16 mm, length 8 mm, on the bottom face of the housing, centred (Z = 55 to Z = 63), black ABS.
   - Camera frame: origin at the centre of the lens front face (0, 0, 63), optical axis along +Z.
   - Target mass about 0.15 kg.
```

**Checkpoint 6**
- [ ] Three separate designs, each with the identical grip block.
- [ ] Grip block width across the V-ridges fits the gripper at a 30 mm finger opening (15 mm per finger).
- [ ] TCP / camera frame coordinates recorded for `tools.yaml`.

---

### Stage 7 — Final review before export

```text
Final review of the RIVET_robot design before URDF export. Do not change geometry unless I confirm.

1) List every component in the design with its material and mass, and the total moving mass from "carriage" down to the fingers.
2) List every joint with: name, type, parent component, child component, origin coordinates, axis direction, and motion limits.
3) Check and report:
   - Are there any loose bodies at the root level (not inside a component)?
   - Are there any rigid groups or as-built joints between moving links?
   - Is "base_link" grounded?
   - Do the axes of wrist_roll_1_joint, wrist_pitch_joint and wrist_roll_2_joint intersect at (60, 0, 675)?
   - With all joints at zero, is the arm pointing straight up with the TCP at (60, 0, 805)?
4) Flag anything that deviates from the specification I gave in steps 0 to 5.
```

**Checkpoint 7** — compare the report against Sections 3, 4, 6 and 7 of this document. Fix deviations before exporting.

---

## 10. Export to URDF

### 10.1 Exporter

Use a ROS 2–compatible variant of the **fusion2urdf** add-in (several forks exist on GitHub). Before exporting, read the README of the fork you install, because requirements differ between forks. Common ones:
- The root component must be named `base_link` (already done in this spec).
- Component and joint names must not contain spaces or special characters.
- Supported joint types are usually Revolute, Slider and Rigid only (this spec uses only those).
- Some forks ignore joint limits or export them in the wrong unit. Always verify in the URDF.

### 10.2 Export Outputs

Expected package structure (names vary by fork):

```
rivet_description/
├── urdf/
│   └── rivet.xacro            (or .urdf)
├── meshes/
│   └── *.stl
└── launch/
    └── display.launch.py      (if the fork generates one)
```

The robot and each tool are exported separately (tools as their own small packages or as extra models inside `rivet_tools`).

### 10.3 Post-Export Edits (in VS Code, not Fusion)

1. **Rename / reorganise** into the workspace layout from the concept document (`rivet_description`, `rivet_tools`).
2. **Mimic joint:** declare `finger_right_joint` as a mimic of `finger_left_joint`.
3. **Add frames:** a `gripper_tcp` fixed frame at the TCP (70 mm beyond the flange face), and `tool_<name>_tcp` / `camera_optical` frames in the tool models.
4. **Collision geometry:** replace detailed STL collisions with primitives (boxes/cylinders) per link, or simplified convex meshes.
5. **ros2_control tags:** add the `<ros2_control>` block for J0–J6 and the gripper, and the `gz_ros2_control` plugin.
6. **Joint dynamics:** add `<dynamics damping="..." friction="..."/>` with small values to every joint to help simulation stability.
7. **Effort and velocity limits:** fill `effort` and `velocity` in each `<limit>` from the joint table in `RIVET_concept.md` (Section 5.3).

---

## 11. Post-Export Validation

Run these before moving to M1 (Gazebo).

```bash
# 1. Check URDF syntax and tree
xacro rivet.xacro > /tmp/rivet.urdf
check_urdf /tmp/rivet.urdf

# 2. Visualise and move every joint by hand
ros2 launch rivet_description display.launch.py   # RViz + joint_state_publisher_gui
```

| Check | Expected |
|---|---|
| `check_urdf` tree | `base_link → carriage → turret → upper_arm → forearm → wrist_1 → wrist_2 → flange → gripper_base → finger_left / finger_right` |
| Units | Lengths in metres (e.g., `upper_arm_len` appears as 0.28) |
| Mesh scale | Robot appears at the right size in RViz next to a 1 m grid |
| Joint axes | Each slider in the GUI moves the expected link around/along the expected axis |
| Joint signs | Positive J2, J3, J5 tilt the arm toward +Y (the user) |
| Limits | Sliders stop at the limits in Section 6 |
| Wrist | With J5 = 90°, rotating J4 and J6 does not move the wrist centre |
| Inertia | Every link has positive, plausible mass and inertia (no zeros, no huge values) |
| TF | `ros2 run tf2_ros tf2_echo base_link gripper_tcp` at zero pose gives (0.06, 0, 0.805) |

When every row passes, M0 is complete.

---

## 12. Common Failure Modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Robot is 1000× too big or too small in RViz | mm vs m mismatch in meshes | Set the mesh `scale` to 0.001 in the URDF, or fix the exporter setting |
| A link spins around a point far away from its joint | Joint origin not on the axis in Fusion | Edit the joint in Fusion, snap the origin to the axis, re-export |
| Joint rotates the wrong way | Axis direction flipped | Flip the `<axis>` sign in the xacro and record the change |
| Links fly apart or jitter in Gazebo later | Zero or wrong inertia, solid links far too heavy | Re-check materials and shells; check masses against Section 7 |
| Several links move together when one joint moves | Rigid group or as-built joint instead of a proper joint | Replace with the correct Revolute/Slider joint |
| Exporter fails or skips links | Loose bodies at root, unsupported joint type, spaces in names | Stage 7 review; rename; wrap bodies in components |
| Fingers move in the same direction | Wrong slider direction on one finger | `finger_left_joint` is −X, `finger_right_joint` is +X |
| Wrist centre moves when J4/J6 rotate | Wrist axes do not intersect | Re-align the wrist_1 yoke and wrist_2 hub to (60, 0, 675) |
