# RIVET — M0 hand-off (as-built robot)

Final state of the Fusion 360 model at the end of milestone M0. This document is the source of truth for robot geometry, joints, limits, masses and frames.

| Design | Version | Notes |
|---|---|---|
| `RIVET_robot` | v11 — "M0 complete – shoulder limit +105°" | Robot (rail + arm + gripper) |
| `RIVET_tool_suction` | v2 | Version description still mentions an old mass exception; it was closed by the tool mass rule (item 7 below) |
| `RIVET_tool_magnet` | v1 | |
| `RIVET_tool_camera` | v1 | |

The ROS description generated from this model is `src/rivet_description`; its forward kinematics reproduce seven poses measured in Fusion within 1e-6 mm.

## Masses

| Link | Material | Mass (kg) |
|---|---|---:|
| base_link (rail, fixed) | Aluminium 6061 | 1.856390 |
| carriage | Aluminium 6061 + steel | 0.611072 |
| turret | Aluminium 6061 + steel | 0.592311 |
| upper_arm | Aluminium 6061 + steel | 0.648051 |
| forearm | Aluminium 6061 + steel | 0.456459 |
| wrist_1 | Aluminium 6061 + steel | 0.199437 |
| wrist_2 | Aluminium 6061 + steel | 0.137663 |
| flange | Aluminium 6061 | 0.038570 |
| gripper_base | ABS + steel | 0.212303 |
| finger_left / finger_right | ABS + rubber | 0.009658 each |
| **Moving mass on the rail** | | **2.915181** |

| Tool | Mass (kg) |
|---|---:|
| tool_suction | 0.065591 |
| tool_magnet | 0.110463 |
| tool_camera | 0.098394 |

## Joints

Origins in world millimetres at zero pose (arm straight up, carriage at the left rail end).

| Joint | Type | Parent → child | Origin (mm) | Axis | Limits |
|---|---|---|---|---|---|
| rail_joint | Slider | base_link → carriage | (60, 0, 52.5) | +X | 0 – 1280 mm |
| base_yaw_joint | Revolute | carriage → turret | (60, 0, 65) | +Z | −170° – 170° |
| shoulder_joint | Revolute | turret → upper_arm | (60, 0, 145) | −X | −90° – 105° |
| elbow_joint | Revolute | upper_arm → forearm | (60, 0, 425) | −X | −120° – 120° |
| wrist_roll_1_joint | Revolute | forearm → wrist_1 | (60, 0, 615) | +Z | −180° – 180° |
| wrist_pitch_joint | Revolute | wrist_1 → wrist_2 | (60, 0, 675) | −X | −120° – 120° |
| wrist_roll_2_joint | Revolute | wrist_2 → flange | (60, 0, 675) | +Z | −180° – 180° |
| gripper_mount | Rigid | flange → gripper_base | (60, 0, 735) | — | — |
| finger_left_joint | Slider | gripper_base → finger_left | (60, 0, 770) | −X | 0 – 40 mm |
| finger_right_joint | Slider | gripper_base → finger_right | (60, 0, 770) | +X | 0 – 40 mm |

11 links, 10 joints, `base_link` grounded. The three wrist axes intersect at (60, 0, 675) mm (measured distance ≤ 7e-15 mm). Gripper TCP at zero pose: (60, 0, 805) mm.

## Tool frames

Tool origin = centre of the grip-block top face, +Z away from the gripper.

| Tool | TCP / camera frame (mm) | (m) |
|---|---|---|
| suction | (0, 0, 85) | (0, 0, 0.085) |
| magnet | (0, 0, 65) | (0, 0, 0.065) |
| camera | (0, 0, 63), optical axis +Z | (0, 0, 0.063) |

When a tool is gripped in the robot zero pose, its origin is at (60, 0, 795) mm: 60 mm beyond the flange face and 10 mm short of the gripper TCP. The grip block then spans Z 795–820 mm with its ridge centre at 805 mm. The grip-block top pins are cosmetic.

## Accepted specification corrections

1. **Carriage stack-up:** block 120 × 60 × 25 mm at Z 25–50 with a downward channel 40 mm wide × 15 mm deep; plate 120 × 100 × 15 mm at Z 50–65. J0 unchanged.
2. **Elbow limit:** ±150° → ±120° (measured self-collision onset ±122.6°). Geometry unchanged; the elbow crossbar was lowered 5 mm during S3 for clearance.
3. **Finger pads:** 2 mm rubber on the distal 25 mm (Z 795–820). 90° V-groove centred at Z 805, 2 mm deep from the pad surface. Pad surfaces are the contact faces: closed at X = 60, 30 mm gap at 15 mm/finger, 80 mm gap at 40 mm/finger.
4. **Gripper body:** widened 70 → 120 mm (X 0–120, Z 735–770) so the fingers stay above the body at full stroke.
5. **Grip block placement:** top at Z 795, bottom at Z 820 when gripped at zero pose; pins are cosmetic.
6. **Reaching pose below Z = 0** is expected (no bench in the CAD model).
7. **Tool mass rule:** tool masses follow the specified geometry and materials (no tuning); each tool ≤ 0.20 kg.
8. **Shoulder limit:** max +110° → +105° (measured self-collision onset +105.66°). Both endpoints verified collision-free.

Motor dummies (all steel), final diameter × length (mm), sized under spec §7.3 to meet link mass targets: J0 40×20, J1 30×20, J2 30×15, J3 20×15, J4 30×25, J5 25×15, J6 20×20, gripper 25×40.

## Retained geometry assumptions

- Wall thickness 3 mm; the rail is an open-ended tube, carriage and end stops are closed shells.
- Turret plates Y ±35, Z 105–180, Ø20 bore. Elbow crossbar 82 × 50 × 10 at Z 375–385.
- Wrist yoke Y ±20, Z 630–700. Flange hollow with internal bosses so the pin holes keep a 6 mm floor.
- Gripper guide slot 120 × 6 × 1 mm at Z 769–770. ABS fingers at X 46–58 / 62–74; pads fill X 58–60 / 60–62.
- Tools are solid. Identical grip block 30 × 20 × 25 mm with 90° × 2 mm ridges at Z 10; Ø4 × 4 pins at X ±8; dock lip 36 × 26 × 3 at Z 25–28.

## Verification

Joint-limit sweep (each joint to min and max, others at zero): no inter-link volume interference after corrections 2 and 8. Combined audit pose (J0 = 640 mm, J1 = −60°, J2 = 80°, J3 = 50°, J5 = 40°): no interference; TCP (1124.207, 244.916, −95.100) mm. Endpoint tests are not a guarantee for every joint combination; self-collision in other poses is handled by MoveIt (M2).
