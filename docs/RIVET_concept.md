# RIVET

**Rail-mounted Inspection & Vise arm with Exchangeable Tools**

A simulated engineering-workbench assistant robot, designed in Fusion 360 and simulated with ROS 2 + Gazebo.

| | |
|---|---|
| **Status** | Concept / pre-design |
| **Target stack** | ROS 2 Jazzy, Gazebo Harmonic, ros2_control, MoveIt 2 |
| **Design tool** | Autodesk Fusion 360 (AI-assisted via Fusion MCP) |
| **Scope** | Simulation only (no physical hardware) |
| **Dev environment** | WSL2 (Ubuntu 24.04) + VS Code (Remote - WSL) |
| **AI footprint** | No heavy models. Classical perception (ArUco + OpenCV) and classical motion planning |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Motivation](#2-motivation)
3. [Goals and Non-Goals](#3-goals-and-non-goals)
4. [Workbench Environment](#4-workbench-environment)
5. [Robot Design Specification](#5-robot-design-specification)
6. [Tool System](#6-tool-system)
7. [Fusion 360 Design Guidelines](#7-fusion-360-design-guidelines)
8. [Software Stack](#8-software-stack)
9. [System Architecture](#9-system-architecture)
10. [Operating Modes](#10-operating-modes)
11. [Reference Demo Scenario](#11-reference-demo-scenario)
12. [Perception](#12-perception)
13. [Simulation Implementation Notes](#13-simulation-implementation-notes)
14. [User Interface](#14-user-interface)
15. [Evaluation Plan](#15-evaluation-plan)
16. [Milestones](#16-milestones)
17. [Risks and Mitigations](#17-risks-and-mitigations)
18. [Future Extensions](#18-future-extensions)
19. [Design Decisions and Open Questions](#19-design-decisions-and-open-questions)
20. [Glossary](#20-glossary)

---

## 1. Overview

RIVET is a robotic assistant for a general engineering workbench, the kind of bench used for mechanical assembly, electronics work, prototyping and repair. It consists of a compact 6-DOF arm mounted on a linear rail along the back edge of the bench, with a passive tool changer at the wrist.

RIVET performs three core jobs:

| Mode | What it does | Name origin |
|---|---|---|
| **Fetch & Return** | Picks tools from a pegboard, hands them to the user, and puts them back afterward | (supporting mode) |
| **Vise** | Holds a workpiece (bracket, casing, PCB, etc.) steady at a user-chosen pose, acting as a "third hand" | **V**ise |
| **Inspection** | Swaps to a camera head, scans a workpiece in a raster pattern, and stitches a single high-resolution image | **I**nspection |

The rail (**R**ail-mounted) lets a small arm reach almost the entire bench, and the tool changer (**E**xchangeable **T**ools) lets one arm handle very different objects.

---

## 2. Motivation

Working at an engineering bench involves a lot of low-value but constant overhead:

- Reaching for and putting back tools, which breaks concentration.
- Needing a third hand to hold a part while fastening, soldering or measuring.
- Documenting or visually checking an assembly, which usually means juggling a phone camera.

Existing desk-scale arms usually have a fixed base, a single gripper, and a small reachable area relative to a full workbench. RIVET explores three design responses:

1. **Reach without size.** A linear rail extends the workspace along the bench while the arm itself stays small, light and stiff.
2. **Versatility without complexity.** A tool changer lets the arm use the right end-effector for each object instead of forcing one gripper to do everything.
3. **Usefulness without heavy AI.** Every function relies on classical robotics (kinematics, planning, fiducial-based perception). The project runs comfortably on a laptop.

---

## 3. Goals and Non-Goals

### 3.1 Goals

- **G1.** Design the full robot (rail, arm, tool flange, tools) in Fusion 360 and export it to a working URDF.
- **G2.** Simulate the robot in Gazebo Harmonic with ros2_control and plan motions with MoveIt 2.
- **G3.** Implement the three operating modes (Fetch & Return, Vise, Inspection) end to end.
- **G4.** Implement automatic tool changing for passive tools.
- **G5.** Evaluate each mode quantitatively (success rate, accuracy, cycle time) over randomized trials.
- **G6.** Deliver a single integrated demo scenario that uses every mode and every tool.

### 3.2 Non-Goals

- Building or controlling physical hardware.
- Learning-based control (RL, imitation learning, VLA models) or large language models.
- Fine dexterous manipulation (e.g., actually turning a screw, soldering).
- Simulating structural deflection or transmission dynamics (Gazebo treats links as rigid bodies).
- Human motion modelling beyond simple static or scripted actors.

---

## 4. Workbench Environment

### 4.1 Bench Dimensions

| Parameter | Value |
|---|---|
| Bench size | 160 cm (W) × 70 cm (D) |
| Bench height | 90 cm (standing bench) |
| Rail length | ~140 cm usable, along the back edge |
| User side | Front edge |

### 4.2 Layout

```
                  ┌──────────────────────── 160 cm ────────────────────────┐
     BACK         │ [TOOL DOCK] ═══════════ RAIL (~140 cm) ═══════════════ │
                  │ [ PEGBOARD:  screwdriver | hex key | pliers |          │
                  │              caliper | tweezers | multimeter ]          │
                  │                                                         │  70 cm
                  │  [PART TRAY]          WORK AREA           [FASTENER BIN]│
                  │                                                         │
     FRONT        │ ░░░░░░░░░░░░░░░░░░░ HAND-OVER ZONE ░░░░░░░░░░░░░░░░░░░░ │
                  └─────────────────────────────────────────────────────────┘
                                          (user)
```

| Zone | Purpose |
|---|---|
| **Tool dock** | Holds the exchangeable tools (suction, magnet, camera head), located at one end of the rail |
| **Pegboard** | Fixed slots with known poses for hand tools. Each tool carries an ArUco marker for verification |
| **Part tray** | Workpieces: casing halves, brackets, PCBs |
| **Fastener bin** | Screws, nuts, small metal parts |
| **Work area** | Central zone where assembly and inspection happen |
| **Assembly fixture** | Passive cradle in the work area that holds a workpiece while the arm is busy with another task |
| **Hand-over zone** | ~15 cm strip along the front edge. RIVET delivers items here and does not reach further toward the user |

### 4.3 Sensors in the Environment

- **Overhead camera (static):** RGB, mounted above the bench center and covering the full surface. Used for object detection and pose estimation.
- **Wrist camera (on the camera tool):** used only in Inspection mode.

### 4.4 Simulated Objects

| Category | Examples | Simplified geometry |
|---|---|---|
| Hand tools | Screwdriver, hex key, pliers, caliper, tweezers, multimeter | Boxes / cylinders with realistic mass and dimensions |
| Workpieces | Enclosure top and bottom, bracket, PCB | Box primitives |
| Fasteners | Screws, nuts | Slightly enlarged cylinders (see Section 13.4) |

All graspable objects carry an ArUco marker texture on their top face.

---

## 5. Robot Design Specification

### 5.1 Kinematic Structure

```
world
 └── rail_base (fixed to bench back edge)
      └── [J0: prismatic, rail]  carriage
           └── [J1: revolute, base yaw]  turret
                └── [J2: revolute, shoulder pitch]  upper_arm
                     └── [J3: revolute, elbow pitch]  forearm
                          └── [J4: revolute, wrist roll]  wrist_1
                               └── [J5: revolute, wrist pitch]  wrist_2
                                    └── [J6: revolute, wrist roll]  flange
                                         └── [tool changer interface]
                                              └── active tool
```

- **Total actuated DOF:** 7 (1 prismatic + 6 revolute), giving a kinematically redundant system.
- **Spherical wrist:** the axes of J4, J5 and J6 intersect at one point. This decouples position from orientation and makes IK more robust.
- **Why 6 DOF on the arm:** Vise mode requires arbitrary orientation of the held workpiece. A 5-DOF arm cannot reach every orientation at every position.

### 5.2 Preliminary Dimensions

| Segment | Length | Notes |
|---|---|---|
| Carriage + turret height | ~10 cm | From rail top to shoulder axis |
| Upper arm (J2 → J3) | ~28 cm | |
| Forearm (J3 → wrist center) | ~25 cm | |
| Wrist center → flange face | ~6 cm | |
| Flange → tool tip | ~4–10 cm | Depends on tool |
| **Max reach (J1 axis → tool tip)** | **~60–63 cm** | |

**Coverage check:** with the rail on the back edge and a ~60 cm reach, the arm covers the full bench width and depth except the front ~10–15 cm, which is the hand-over zone and the user's working area by design.

### 5.3 Joint Table (Preliminary)

| Joint | Type | Range | Max velocity | Est. peak torque/force |
|---|---|---|---|---|
| J0 rail | Prismatic | 0 – 1.28 m | 0.30 m/s | ~50 N |
| J1 base yaw | Revolute | ±170° | 90°/s | ~5 Nm |
| J2 shoulder | Revolute | −90° to +105° (collision limit) | 60°/s | ~15 Nm |
| J3 elbow | Revolute | −120° to +120° (collision limit) | 60°/s | ~7 Nm |
| J4 wrist roll | Revolute | ±180° | 120°/s | ~1.5 Nm |
| J5 wrist pitch | Revolute | ±120° | 120°/s | ~1.5 Nm |
| J6 wrist roll | Revolute | ±180° | 120°/s | ~1 Nm |
| Gripper | Prismatic (×2, mimic) | 0 – 40 mm per finger | 50 mm/s | ~20 N grip |

Angles are measured from the zero pose (arm pointing straight up); positive pitch tilts toward the user. Exact joint origins, axes and the zero pose are defined in `RIVET_fusion_design_spec.md`.

**Torque estimate basis (J2, worst case: arm fully horizontal):**

| Mass element | Mass | Lever arm | Moment |
|---|---|---|---|
| Payload (tool + object) | 0.5 kg | 0.63 m | 0.315 kg·m |
| Upper arm | 0.6 kg | 0.14 m | 0.084 kg·m |
| Forearm | 0.5 kg | 0.405 m | 0.203 kg·m |
| Wrist + flange | 0.4 kg | 0.58 m | 0.232 kg·m |
| **Total** | | | **0.834 kg·m → ~8.2 Nm** |

With a safety factor of about 1.8, J2 is specified at ~15 Nm. J3 follows the same method (~3.5 Nm static, specified at ~7 Nm). These numbers are first-pass estimates to be refined once Fusion provides actual link masses.

### 5.4 Mass Budget (Target)

| Component | Target mass |
|---|---|
| Carriage + turret | 1.2 kg |
| Upper arm | 0.6 kg |
| Forearm | 0.5 kg |
| Wrist assembly | 0.4 kg |
| Parallel gripper | 0.25 kg |
| Exchangeable tool (each) | 0.1–0.2 kg |
| **Moving mass on rail** | **~3 kg** |

### 5.5 Payload

- **Rated payload:** 0.5 kg, including the active tool.
- **Typical objects:** hand tools (50–300 g), enclosures (100–300 g), PCBs (20–80 g), fasteners (<10 g).

---

## 6. Tool System

### 6.1 Tool Changer Interface

A passive mechanical interface at the flange:

- Two alignment pins and a conical seat for repeatable positioning.
- A spring latch engaged by pressing the tool into the dock, and released by a sideways slide-out motion at the dock.
- No electrical or pneumatic pass-through is modelled (simulation only).

**In simulation**, the latch is implemented with Gazebo's `DetachableJoint` system (see Section 13.3).

### 6.2 Tool Set

| Tool | Use cases | Mount type | Simulation method |
|---|---|---|---|
| **Parallel gripper** | Hand tools, workpieces, PCBs | **Permanent in v1** | Two mimic prismatic joints with a gripper controller |
| **Suction cup** | PCBs, flat panels, small flat components | Exchangeable | `DetachableJoint` between suction tip and object on "vacuum on" |
| **Magnetic gripper** | Screws, nuts, brackets, metal parts | Exchangeable | `DetachableJoint` to objects tagged as ferromagnetic |
| **Camera head** | Inspection scans | Exchangeable | Camera sensor on the tool link (1280 × 960 px, ~60° HFOV) |

### 6.3 Why the Gripper Is Permanent in v1

A tool with actuated joints (the gripper) that can be detached means its controller must work across separate Gazebo models, which adds a lot of integration complexity. In v1:

- The parallel gripper is fixed to the flange.
- Passive tools (suction, magnet, camera) attach **in front of / between** the gripper fingers via a dedicated adapter, or the gripper grasps the tool's handle directly (grasp-to-mount).

A fully detachable gripper is listed as a future extension.

> **Decided:** v1 uses a permanent gripper with passive tools mounted onto it. See [Design Decisions](#19-design-decisions-and-open-questions).

### 6.4 Tool Dock

- Located at one end of the rail (left end by default).
- One slot per exchangeable tool, with a known fixed pose for each slot.
- Each docked tool carries an ArUco marker so its presence can be verified before a tool change.

---

## 7. Fusion 360 Design Guidelines

The model will be generated with AI assistance through the Fusion 360 MCP. AI-generated CAD tends to look right but be kinematically wrong, so the following constraints should be stated explicitly in the design prompts and checked afterward.

### 7.1 Structure Rules

1. **One component per link:** `rail_base`, `carriage`, `turret`, `upper_arm`, `forearm`, `wrist_1`, `wrist_2`, `flange`, `gripper_base`, `finger_left`, `finger_right`, plus one component per tool.
2. **Joints, not rigid groups.** Use Fusion **joints** (revolute / slider) between components.
3. **Joint origins exactly on the rotation axes.** The origin of each revolute joint must lie on its axis. The three wrist axes must intersect at one point.
4. **Consistent axis convention:** Z up in the world frame, rail along X, and each joint axis aligned with a principal axis of its parent where possible.
5. **Joint limits** defined in Fusion so they carry over into the export (see the joint table in 5.3).
6. **Materials** assigned to every component (e.g., aluminium for structural links, ABS/PLA for covers) so mass and inertia are computed.
7. **Units:** design in millimetres, but verify that the exported URDF uses metres.

### 7.2 Geometry Rules

- **v1: simple geometry.** Extrudes, revolves and fillets. No cosmetic details until the pipeline is validated.
- Keep **motor housings** as simple cylinders with realistic mass at each joint.
- Provide an internal **cable channel** (cosmetic only, not simulated).
- Model the **tool flange** precisely, since the tool changer depends on it.
- **Collision geometry:** keep a separate simplified version (boxes/cylinders), or generate convex hulls after export.

### 7.3 Export Pipeline

```
Fusion 360 design
   → fusion2urdf (ROS 2 variant) export
   → URDF + STL meshes
   → convert to xacro, add ros2_control tags, add gripper / tool frames
   → check in RViz with joint_state_publisher_gui
   → spawn in Gazebo
```

### 7.4 Validation Checklist (before going to Gazebo)

- [ ] Every joint rotates or slides around the correct axis in RViz.
- [ ] Joint limits match the spec.
- [ ] Mesh scale is correct (no 1000× errors).
- [ ] Link masses roughly match the mass budget (Section 5.4).
- [ ] Inertia tensors are positive-definite and plausible.
- [ ] The TF tree matches the kinematic structure in Section 5.1.
- [ ] The wrist axes intersect at one point.

---

## 8. Software Stack

| Layer | Choice |
|---|---|
| OS | Ubuntu 24.04 on WSL2 (Windows host) |
| Editor | VS Code with the Remote - WSL extension |
| Middleware | ROS 2 Jazzy (LTS) |
| Simulator | Gazebo Harmonic (paired with Jazzy) |
| ROS–Gazebo bridge | `ros_gz_bridge`, `ros_gz_sim` |
| Control | `ros2_control`, `gz_ros2_control`, `joint_trajectory_controller`, gripper controller |
| Motion planning | MoveIt 2 (OMPL + Pilz industrial motion planner for linear moves) |
| IK solver | `pick_ik` or TRAC-IK (instead of the default KDL, because of the 7-DOF redundancy) |
| Perception | OpenCV (`cv2.aruco`), `cv_bridge`, `image_geometry` |
| Task logic | Python state machines (v1), optionally BehaviorTree.CPP later |
| UI | rqt plugin or PyQt, plus RViz |
| Languages | Python (tasks, perception, UI), C++ where performance matters |

### 8.1 Development Environment (WSL2 + VS Code)

**Setup**
- Install Ubuntu 24.04 in WSL2, then ROS 2 Jazzy and Gazebo Harmonic inside it.
- GUI apps (Gazebo, RViz, rqt) run through **WSLg**, with no extra X server needed on recent Windows builds.
- Keep the workspace (`~/rivet_ws`) on the **Linux filesystem**, not under `/mnt/c/...`. Builds and file watching are much slower across the Windows/Linux boundary.
- Open the workspace with `code .` from the WSL terminal. VS Code then runs in Remote - WSL mode, and extensions run inside Linux.

**Recommended VS Code extensions (installed in the WSL remote)**
- Python, Pylance
- C/C++ (or clangd)
- ROS (syntax, launch file support, URDF preview)
- XML (URDF/SDF/xacro editing)
- CMake Tools

**Useful settings**
- Source ROS in `~/.bashrc` (`source /opt/ros/jazzy/setup.bash` and the workspace overlay) so the integrated terminal and Python analysis see ROS packages.
- Build with `colcon build --symlink-install` so Python edits apply without rebuilding.
- Add `"python.analysis.extraPaths"` pointing at `/opt/ros/jazzy/lib/python3.12/site-packages` for autocompletion of ROS Python APIs.

**Rendering performance on WSL2**
- Check that GPU acceleration is active: `glxinfo -B` should report the GPU (via the D3D12 Mesa driver), not `llvmpipe`.
- Update the Windows GPU driver and WSL itself (`wsl --update`) if Gazebo falls back to software rendering.
- If the GUI is slow, run the Gazebo server headless (`gz sim -s`) and open the GUI only when needed. RViz is usually enough for day-to-day planning work.
- Keep collision meshes simple and shadows disabled (see Section 13.4).

---

## 9. System Architecture

### 9.1 Package Layout

```
rivet_ws/src/
├── rivet_description/     # URDF/xacro (rail + arm + gripper), meshes from Fusion, ros2_control tags
├── rivet_tools/           # Tool models (SDF), tool registry (YAML), attach/detach helpers
├── rivet_gazebo/          # Workbench world, pegboard, dock, objects, cameras, launch files
├── rivet_moveit_config/   # SRDF, planning groups, kinematics, controllers, planning scene setup
├── rivet_interfaces/      # Custom msgs/srvs/actions
├── rivet_perception/      # ArUco detection → object poses in the world frame
├── rivet_skills/          # Action servers: pick, place, handover, change_tool, hold, scan
├── rivet_tasks/           # Mode logic: fetch_return, vise, inspect, demo sequence
├── rivet_ui/              # Operator GUI
└── rivet_eval/            # Trial randomization, metric logging, analysis scripts
```

### 9.2 Data Flow

```
┌──────────────┐   image + camera_info   ┌──────────────────┐   DetectedObjectArray
│ Gazebo       │ ──────────────────────▶ │ rivet_perception │ ─────────────────────┐
│ (overhead &  │                         └──────────────────┘                      │
│  wrist cams) │                                                                    ▼
│              │                                                          ┌──────────────┐
│              │                                                          │ rivet_tasks  │◀── UI commands
│              │                                                          └──────┬───────┘
│              │                                                                 │ action goals
│              │                                                                 ▼
│              │   joint commands        ┌──────────────────┐   MoveIt API  ┌──────────────┐
│              │ ◀────────────────────── │ ros2_control     │ ◀──────────── │ rivet_skills │
│              │ ──────────────────────▶ │ (gz_ros2_control)│               └──────┬───────┘
│              │   joint states          └──────────────────┘                      │
│              │                                                                    │ attach/detach
│              │ ◀──────────────────────────────────────────────────────────────────┘ (DetachableJoint
└──────────────┘                                                                       via ros_gz_bridge)
```

### 9.3 TF Tree (Simplified)

```
world
├── bench
│   ├── overhead_camera_link → overhead_camera_optical
│   ├── pegboard → slot_<tool_name> (static, from YAML)
│   ├── tool_dock → dock_slot_<tool_name> (static, from YAML)
│   └── handover_zone
└── rail_base → carriage → turret → upper_arm → forearm → wrist_1 → wrist_2 → flange
                                                                              ├── gripper_tcp
                                                                              └── tool_<name>_tcp (when attached)
```

### 9.4 MoveIt Planning Groups

| Group | Joints | Use |
|---|---|---|
| `rail_arm` | J0–J6 | Long transfers across the bench |
| `arm` | J1–J6 (rail locked) | Precise local motions: grasping, vise holding, scanning |
| `gripper` | Finger joints | Open / close |

**Planning strategy:** for any target, first move the rail to a pre-computed position that puts the target near the center of the arm's dexterous workspace, then plan with `arm` only. This avoids most redundancy-related IK problems and gives predictable motions. `rail_arm` is used only for free-space transfers.

### 9.5 Interfaces (Draft)

**Messages**

```
# rivet_interfaces/msg/DetectedObject.msg
string   name            # e.g. "screwdriver", "pcb_01"
int32    marker_id
string   category        # "hand_tool" | "workpiece" | "fastener" | "exchangeable_tool"
geometry_msgs/PoseStamped pose
float32  confidence
```

**Actions**

| Action | Goal | Result |
|---|---|---|
| `Pick` | `object_name`, `grasp_type` (gripper / suction / magnet) | success, final grasp pose |
| `Place` | `target_pose` or `zone_name` | success |
| `Handover` | `object_name`, `timeout` | success, `taken` flag, time until the user took the item |
| `ChangeTool` | `tool_name` ("none" to return the current tool) | success, active tool |
| `HoldPose` | `object_name`, `hold_preset` or custom pose | success, hold active |
| `Scan` | `target_object` or region, `overlap_ratio`, `height`, `measure` (bool) | success, path to stitched image, `MeasurementReport` (if requested) |

**Additional messages**

```
# rivet_interfaces/msg/HandoverEvent.msg
string object_name
string event            # "taken" | "returned"
builtin_interfaces/Time stamp

# rivet_interfaces/msg/MeasurementReport.msg
string   object_name
string   reference_id          # entry in inspection_refs.yaml
Feature[] features             # measured features
bool     pass                  # all features within tolerance

# rivet_interfaces/msg/Feature.msg
string  name                   # e.g. "width", "length", "hole_1_x", "hole_1_diameter"
float32 nominal_mm
float32 measured_mm
float32 tolerance_mm
bool    within_tolerance
```

**Topics**

| Topic | Type | Purpose |
|---|---|---|
| `/rivet/handover_events` | `HandoverEvent` | Published by the hand-over monitor when an item is taken from, or returned to, the hand-over zone |

**Services**

| Service | Purpose |
|---|---|
| `/rivet/set_vacuum` | Suction on/off (triggers attach/detach) |
| `/rivet/set_magnet` | Magnet on/off (triggers attach/detach) |
| `/rivet/release_hold` | Ends Vise mode |

### 9.6 Configuration Files

| File | Content |
|---|---|
| `tools.yaml` | Tool name, ArUco ID, mass, TCP offset, dock slot pose, compatible object categories |
| `objects.yaml` | Object name, ArUco ID, category, grasp strategy, home location (pegboard slot / tray / bin) |
| `zones.yaml` | Hand-over zone, work area, tray and bin poses |
| `hold_presets.yaml` | Named Vise poses (e.g., `tilted_30_to_user`, `upright`, `flat`) |
| `inspection_refs.yaml` | Reference dimensions and tolerances per workpiece (outline, hole positions/diameters) |
| `handover.yaml` | Hand-over detection parameters (frame counts, distance thresholds, timeouts) |

---

## 10. Operating Modes

### 10.1 Fetch & Return

**Purpose:** deliver a hand tool to the user and put it back afterward.

**Fetch sequence**

```
[UI: "Fetch <tool>"]
   → verify tool present in its pegboard slot (perception)
   → ensure gripper is the active TCP (ChangeTool "none" if a passive tool is mounted)
   → move rail near the pegboard slot
   → Pick(<tool>)            # pre-grasp → approach → close → lift → retreat
   → move rail near the hand-over zone
   → Handover(<tool>)        # place in hand-over zone, release, retreat
   → hand-over monitor waits until the tool is detected as TAKEN
```

**Return sequence**

```
[trigger: hand-over monitor detects the tool RETURNED to the hand-over zone,
          or UI "Return <tool>" / "Return all"]
   → locate tool in the hand-over zone or work area (perception)
   → Pick(<tool>)
   → move rail near the pegboard slot
   → Place(slot_<tool>)
   → verify slot occupied
```

**Failure handling**

| Failure | Response |
|---|---|
| Tool not in slot | Search the work area and hand-over zone; if not found, report to UI |
| Grasp failed (object not attached after close) | Retry once with a re-estimated pose, then report |
| Tool returned at an odd orientation | Re-estimate the pose from ArUco and adapt the grasp orientation |
| Tool not taken within the timeout | Report to UI; optionally return the tool to its slot automatically |

**Automatic hand-over detection**

RIVET detects by itself whether the user has taken or returned an item, with no confirmation button. A dedicated node (`handover_monitor` in `rivet_perception`) tracks the hand-over zone with the overhead camera:

| Event | Detection rule |
|---|---|
| **Taken** | The delivered item's marker is either absent from the hand-over zone for *N* consecutive frames, or has moved more than *d* cm away from its drop pose (picked up and carried off) |
| **Returned** | A known tool's marker appears inside the hand-over zone and stays still (pose change < *ε*) for *T* seconds, and the arm is not currently carrying anything |

- Defaults (tunable in `handover.yaml`): *N* = 15 frames (~0.5 s at 30 fps), *d* = 5 cm, *ε* = 5 mm, *T* = 1.5 s.
- **Debouncing:** a short marker dropout (occlusion, noise) must not trigger a false "taken" event. Hence the consecutive-frame requirement.
- **Arm occlusion:** detection is paused while the arm itself is inside or above the hand-over zone, since the arm can hide the marker.
- Events are published on `/rivet/handover_events` and consumed by `rivet_tasks`.

**Simulated user**

Because there is no real person in the simulation, a **scripted user node** (`rivet_eval/sim_user`) plays the user's role:
- "Takes" a delivered tool by moving it out of the hand-over zone (Gazebo `set_pose` service), or by removing it temporarily to emulate the tool being in use.
- "Returns" a tool by placing it back into the hand-over zone at a random position and orientation.
- Uses randomized delays, so detection latency and robustness can be measured.
- Can also inject edge cases: brief occlusion of the marker, the tool nudged but not taken, the tool returned upside-down or partly outside the zone.

### 10.2 Vise ("Third Hand")

**Purpose:** hold a workpiece rigidly at a pose that is convenient for the user.

**Sequence**

```
[UI: "Hold <workpiece>" + preset or custom pose]
   → choose a grasp tool (gripper for brackets/casings, suction for PCBs/panels)
   → Pick(<workpiece>)
   → plan to the hold pose with the `arm` group (rail locked)
   → HoldPose: keep the joint trajectory controller holding position
   → [UI sliders allow fine adjustment of hold orientation and position]
[UI: "Release"]
   → return the workpiece to the tray, or place it in the work area
```

**Hold presets (initial)**

| Preset | Description |
|---|---|
| `flat` | Workpiece horizontal, at 15 cm above bench, centered in front of the user |
| `tilted_30_to_user` | Tilted 30° toward the user |
| `upright` | Vertical, facing the user |
| `custom` | Set via UI sliders (x, y, z, roll, pitch, yaw within limits) |

**Constraints**
- The held workpiece must remain outside the hand-over zone boundary minus a safety margin, so the arm itself never enters the user's space.
- The hold pose must have a manipulability above a threshold, to avoid holding near singularities.

### 10.3 Inspection

**Purpose:** produce a single high-resolution image of a workpiece or assembly.

**Sequence**

```
[UI: "Inspect <object>" or "Inspect region"]
   → ChangeTool("camera_head")
   → get object bounding box from overhead perception
   → generate raster waypoints:
        - constant height above the object (default 12 cm, see D9)
        - camera optical axis pointing straight down
        - overlap between frames (e.g. 30%)
   → execute Cartesian path through the waypoints (Pilz LIN / computeCartesianPath)
   → capture one frame per waypoint
   → stitch frames (OpenCV feature-based stitching, or pose-based mosaicking using known camera poses)
   → save image + metadata (object, timestamp, camera poses)
   → [if measure == true] run dimensional measurement against inspection_refs.yaml
   → publish MeasurementReport, show pass/fail per feature in the UI
   → ChangeTool("none")
```

**Notes**
- Because camera poses are known exactly in simulation, **pose-based mosaicking** (projecting each frame by its known pose) is a reliable baseline. Feature-based stitching can be compared against it.
- Inspection uses classical image processing only (no ML defect classification).

**Dimensional measurement**

The mosaic is built as a top-down, orthographic-like image. With the scan height and camera intrinsics known, it has a known scale (mm per pixel), so features can be measured directly.

Measurement pipeline (OpenCV):

```
stitched mosaic
   → rectify to a top-down view with a known mm/px scale
   → segment the workpiece from the bench (threshold / background difference)
   → outer contour → minimum-area rectangle → width, length, orientation
   → inner features:
        - holes: HoughCircles or contour circularity → centre position + diameter
        - slots / cut-outs: contours inside the outline → position + size
   → express features in the workpiece's own frame (origin at a reference corner)
   → compare with nominal values and tolerances from inspection_refs.yaml
   → MeasurementReport (per-feature measured vs. nominal, pass/fail)
```

Example reference entry:

```yaml
# inspection_refs.yaml
enclosure_bottom:          # 80 × 120 × 40 mm, 4 × M3 corner holes (D8)
  outline:
    width_mm:  80.0
    length_mm: 120.0
    tolerance_mm: 1.0
  holes:
    - { name: mount_1, x_mm: 8.0,  y_mm: 8.0,   diameter_mm: 3.2, tolerance_mm: 0.5 }
    - { name: mount_2, x_mm: 72.0, y_mm: 8.0,   diameter_mm: 3.2, tolerance_mm: 0.5 }
    - { name: mount_3, x_mm: 8.0,  y_mm: 112.0, diameter_mm: 3.2, tolerance_mm: 0.5 }
    - { name: mount_4, x_mm: 72.0, y_mm: 112.0, diameter_mm: 3.2, tolerance_mm: 0.5 }
```

**Scope and limits**
- **2D measurements only** (top-face outline and features). Heights and depths are out of scope unless an RGB-D camera head is added later.
- Achievable accuracy depends on the mm/px scale. Scanning lower gives finer resolution but needs more frames.
- **Ground truth for evaluation** comes from the SDF dimensions of the simulated workpieces. To test the pass/fail logic, `rivet_eval` can spawn deliberately out-of-tolerance variants (e.g., a hole shifted by 2 mm, or a part 3 mm too long).

### 10.4 Tool Change (Supporting Mode)

```
ChangeTool(target):
   if current_tool == target: return
   if current_tool != "none":
       move rail to tool dock
       move to dock_slot_<current_tool> pre-pose
       insert into slot → detach (DetachableJoint detach) → slide out
   if target != "none":
       verify target present in its dock slot (perception)
       move to dock_slot_<target> pre-pose
       approach → attach (DetachableJoint attach) → lift out
   update the MoveIt planning scene (attached collision object + TCP)
```

---

## 11. Reference Demo Scenario

**"Assemble a small enclosure."** One scenario that exercises every mode and every tool.

A single arm cannot hold a workpiece and fetch a tool at the same time. The scenario therefore uses a **passive assembly fixture** in the work area to hold the casing whenever the arm is busy elsewhere, and Vise mode is used at the point where the user benefits most from a held, tilted part.

| Step | Action | Mode | Tool |
|---|---|---|---|
| 1 | Pick the bottom casing from the tray and place it into the assembly fixture | Pick & Place | Gripper |
| 2 | Change to suction; pick the PCB from the tray and place it into the casing | Pick & Place | Suction |
| 3 | Change to magnet; pick screws from the fastener bin and drop them in the hand-over zone | Fetch | Magnet |
| 4 | Change back to the gripper; fetch a screwdriver from the pegboard and hand it over. RIVET detects that the user took it | Fetch | Gripper |
| 5 | *(Simulated user fastens the PCB.)* The user returns the screwdriver to the hand-over zone; RIVET detects the return and puts it back on the pegboard | Return | Gripper |
| 6 | Pick the assembled enclosure from the fixture and hold it tilted toward the user, so the top cover can be fitted | Vise | Gripper |
| 7 | Place the enclosure back into the fixture; change to the camera head; scan it and run the dimensional check against its reference | Inspection | Camera head |
| 8 | Return the camera head to the dock; verify every tool is back in its slot | Return | — |

**Demo success criteria**
- The full sequence completes without manual intervention (the simulated user is scripted).
- Every tool is used at least once, and all three modes run.
- Hand-over "taken" and "returned" events are detected automatically.
- The measurement report passes for the nominal enclosure (and fails correctly for an out-of-tolerance variant, in a second run).
- All tools end up back in their slots, verified by perception.

The single-arm limitation and the fixture workaround are worth discussing in the write-up.

---

## 12. Perception

### 12.1 Approach

Fiducial-based perception with **ArUco markers**:
- Each object and tool has a unique marker ID mapped to its name in `objects.yaml` / `tools.yaml`.
- `cv2.aruco` detects markers and estimates their 6D pose using the camera intrinsics from `camera_info`.
- Poses are transformed into the `world` frame with TF2.

### 12.2 Pipeline

```
/overhead_camera/image_raw + camera_info
   → undistort (identity in simulation)
   → ArUco detection
   → pose estimation (solvePnP with known marker size)
   → marker→object offset (from YAML: marker sits on the object's top face)
   → transform to world frame
   → publish DetectedObjectArray
   → update the MoveIt planning scene (objects as collision objects)
```

### 12.3 Calibration

- **Intrinsics:** read from the simulated `camera_info`.
- **Extrinsics:** a static TF matching the camera pose in the world SDF. No calibration needed in simulation.
- **Optional realism step:** add Gaussian noise to the image or to the estimated poses, to test robustness.

### 12.4 Accuracy Target

- Position error ≤ 1 cm and yaw error ≤ 3° in the `world` frame, across the whole bench surface.

### 12.5 Fallback

If marker-based detection proves too limiting, HSV color segmentation combined with the known bench height can provide 3D position (but not full orientation) for simple objects.

---

## 13. Simulation Implementation Notes

### 13.1 Gazebo ↔ ROS 2

- Spawn the robot from the xacro-generated URDF via `ros_gz_sim create`.
- `gz_ros2_control` plugin in the URDF, with the controller config in `rivet_moveit_config` or `rivet_description`.
- Bridge the camera topics (`image`, `camera_info`) and the DetachableJoint topics with `ros_gz_bridge`.

### 13.2 Controllers

| Controller | Joints |
|---|---|
| `joint_state_broadcaster` | All |
| `rail_arm_controller` (`joint_trajectory_controller`) | J0–J6 |
| `gripper_controller` (`GripperActionController` or `position_controller`) | Finger joints |

### 13.3 Attach/Detach (Grasp, Suction, Magnet, Tool Changer)

Physics-based grasping in Gazebo is unreliable for small objects, so every "hold" uses the `gz::sim::systems::DetachableJoint` system:

- One `DetachableJoint` plugin instance per (holder link, object model) pair that can occur, or a small custom system that creates fixed joints on demand.
- Attach and detach are triggered via Gazebo topics, bridged from ROS 2 services (`set_vacuum`, `set_magnet`, or gripper close/open logic).
- Every attach or detach must be mirrored in the MoveIt planning scene (attach/detach collision object), otherwise planning will collide with or ignore the held object.

> A small custom Gazebo system for dynamic attach/detach may scale better than declaring many `DetachableJoint` instances statically. Decide during M4/M5.

### 13.4 Physics Tuning

- Increase friction coefficients on fingertips and graspable objects.
- Slightly enlarge collision shapes of very small objects (screws, tweezers) to prevent tunnelling.
- Keep physics step size small (e.g., 1 ms) and check that the real-time factor stays acceptable.
- Disable shadows and use simplified collision meshes if the simulation is slow.
- Tune the PID gains in the ros2_control configuration once actual link inertias are known. Unrealistic inertia is the most common cause of joint jitter.

### 13.5 Randomization (for Evaluation)

`rivet_eval` provides a trial generator that:
- Perturbs tool poses in their slots (±2 cm, ±10° yaw).
- Randomizes workpiece positions within the tray and work area.
- Optionally adds perception noise.
- Resets the world between trials.

---

## 14. User Interface

A lightweight operator GUI (rqt plugin or PyQt):

| Panel | Contents |
|---|---|
| **Fetch & Return** | Tool dropdown, "Fetch", "Return all"; live hand-over status (waiting / taken / returned); manual "Return <tool>" as an override |
| **Vise** | Workpiece dropdown, preset buttons, 6 sliders for custom pose, "Release" |
| **Inspection** | Target dropdown, height / overlap settings, "Measure" checkbox, "Scan", link to the last stitched image, per-feature measurement table with pass/fail |
| **Tools** | Current tool indicator, manual "Change tool" |
| **Status** | Current task, step, last error, emergency "Stop" (cancels all active goals) |

RViz runs alongside to show the planning scene, planned trajectories and detected objects.

---

## 15. Evaluation Plan

### 15.1 Metrics

| Area | Metric | Method |
|---|---|---|
| **Reach** | % of bench surface reachable (with rail vs. without rail) | Sample a grid of points over the bench and run IK for a top-down grasp pose at each |
| **Fetch & Return** | Success rate, mean cycle time | ≥20 randomized trials per tool |
| **Vise** | Position drift (mm) and settling time under an applied disturbance force | Apply a wrench to the held object via Gazebo; log the TCP pose |
| **Hand-over detection** | Detection latency (s), false "taken" rate, missed event rate | Scripted user with randomized timing and injected occlusions |
| **Inspection** | Coverage of the target's top face (%), stitching alignment error (px) | Compare the mosaic against a ground-truth top-down render |
| **Measurement** | Absolute error per feature (mm); pass/fail accuracy | Nominal parts and deliberately out-of-tolerance variants vs. SDF ground truth |
| **Tool change** | Success rate, mean change time | ≥20 cycles per tool |
| **Tool benefit** | Grasp success per object category: right tool vs. gripper only | Same object set, two conditions |
| **Perception** | Pose error vs. Gazebo ground truth | Across the full bench surface |
| **Demo** | End-to-end completion rate | ≥10 runs of the reference scenario |

### 15.2 Comparative Studies (Optional)

- **Rail vs. no rail:** same arm, fixed base at bench center vs. on rail. Compare reachable area and joint torque demand.
- **Arm length sensitivity:** vary upper arm / forearm lengths (exported as Fusion parameter variants). Compare coverage vs. peak torque.
- **Feature-based vs. pose-based stitching** in Inspection mode.

### 15.3 Reporting

- Per-metric tables with mean ± std over trials.
- Failure analysis: categorize every failed trial (perception, IK/planning, grasp, attach logic, timeout).

---

## 16. Milestones

| # | Milestone | Done when |
|---|---|---|
| **M0** | Fusion design → URDF | All 7 joints and the gripper move correctly in RViz; validation checklist (7.4) passes |
| **M1** | Gazebo + ros2_control | Robot spawns stably; every joint follows trajectory commands without jitter |
| **M2** | MoveIt 2 | Plan and execute to arbitrary bench targets with `rail_arm` and `arm` groups |
| **M3** | Workbench world | Bench, pegboard, dock, tray, bin, objects with markers and overhead camera in place |
| **M4** | Perception | Object poses published in `world` within the accuracy target (12.4) |
| **M5** | Fetch & Return | Full fetch and return cycle for all hand tools, with automatic hand-over detection and the scripted user |
| **M6** | Tool changer | Automatic attach/detach of suction, magnet and camera head from the dock |
| **M7** | Vise | Hold presets + custom pose + disturbance test working |
| **M8** | Inspection + measurement | Raster scan + stitched image for any workpiece; dimensional check produces a correct pass/fail report |
| **M9** | Demo + evaluation | Reference scenario runs end to end; all metrics in 15.1 collected |

M0–M5 already form a complete, demonstrable project. M6–M8 add RIVET's distinctive features. M9 makes it portfolio- and report-ready.

---

## 17. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| AI-generated Fusion model has wrong joint origins or axes | Broken kinematics, wasted time | Explicit structure rules in prompts (Section 7); RViz validation before Gazebo |
| Unrealistic inertia from export | Joint jitter or simulation instability | Assign materials; sanity-check masses; tune ros2_control gains |
| 7-DOF redundancy causes slow or failed IK | Planning failures | Use `pick_ik` / TRAC-IK; two-stage planning (rail first, then `arm`) |
| Grasping small objects is unstable in physics | Dropped objects, failed trials | `DetachableJoint` attach; enlarge collision shapes; higher friction |
| Attach state out of sync with the MoveIt planning scene | Collisions or phantom objects in planning | Single helper that always updates both Gazebo and MoveIt together |
| Many `DetachableJoint` instances become unwieldy | Hard-to-maintain world files | Write a small custom Gazebo system for dynamic attach |
| Low real-time factor on a laptop | Slow iteration | Simplified collision meshes; no shadows; fewer objects during development |
| Scope creep (too many tools and modes) | Unfinished project | Strict milestone order; M0–M5 must be complete before M6+ |
| False hand-over events from marker dropouts | Robot acts on an item the user still needs | Consecutive-frame debouncing; pause detection while the arm occludes the zone |
| Measurement accuracy limited by mm/px scale | Pass/fail errors near tolerance limits | Lower scan height for fine features; report measurement uncertainty alongside results |
| Slow Gazebo rendering under WSL2 | Slow iteration | Verify GPU acceleration; run the server headless; rely on RViz during development |

---

## 18. Future Extensions

- **Detachable gripper** with controller hand-off between tool models.
- **Safety layer:** detect the user's hand entering the arm's workspace (simulated actor + overhead camera) and slow down or stop (speed and separation monitoring).
- **Compliant hold** in Vise mode using an impedance or admittance controller instead of pure position hold.
- **Telescopic forearm variant** as a design comparison (with the caveat that Gazebo cannot show structural deflection).
- **Overhead (inverted) rail variant** to keep the bench surface completely clear.
- **Voice or text commands** via a lightweight intent parser.
- **Sim-to-real path:** low-cost 3D-printed version with servo motors.

---

## 19. Design Decisions and Open Questions

### 19.1 Decisions

| # | Topic | Decision |
|---|---|---|
| D1 | Tool mounting in v1 | Permanent parallel gripper; passive tools (suction, magnet, camera head) mount onto it. A detachable gripper is a future extension |
| D2 | Bench size | 160 × 70 cm, standing height |
| D3 | Hand-over confirmation | Automatic detection of "taken" and "returned" events by perception; no confirmation button (manual override kept in the UI) |
| D4 | Inspection output | Stitched image **plus** 2D dimensional measurement against a reference, with per-feature pass/fail |
| D5 | Platform | WSL2 (Ubuntu 24.04) with VS Code Remote - WSL |
| D6 | Single-arm conflict in the demo | Passive assembly fixture holds the workpiece while the arm does other tasks; demo reordered accordingly (Section 11) |
| D7 | Rail position | Back edge of the bench |
| D8 | Demo enclosure | 80 × 120 × 40 mm casing with 4 M3 mounting holes (Ø3.2 mm) at the corners, 8 mm from each edge (see `inspection_refs.yaml` example in 10.3) |
| D9 | Measurement tolerance and scan setup | Outline ±1 mm, holes ±0.5 mm; camera head 1280 × 960 px, ~60° horizontal FOV; scan height ~12 cm (≈0.11 mm/px, ~14 × 10 cm per frame); the enclosure is covered by a 2 × 1 raster with 30% overlap |

### 19.2 Open Questions

None at the moment. New questions will be added as design work starts.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| **DOF** | Degrees of freedom; number of independent joints |
| **TCP** | Tool center point; the reference point at the tip of the active tool |
| **IK** | Inverse kinematics; computing joint values for a desired TCP pose |
| **Redundant manipulator** | An arm with more DOF than needed for a task (here 7 DOF for 6D poses) |
| **Spherical wrist** | Wrist whose three rotation axes intersect at a single point |
| **ArUco** | Square fiducial markers detectable with OpenCV, giving ID and 6D pose |
| **DetachableJoint** | Gazebo system that creates/removes a fixed joint between two models at runtime |
| **Planning scene** | MoveIt's world model used for collision checking |
| **Manipulability** | Measure of how freely the end-effector can move at a given configuration; near zero at singularities |
| **Mosaicking / stitching** | Combining several overlapping images into one larger image |
