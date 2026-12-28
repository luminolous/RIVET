"""Check the RIVET MuJoCo model: kinematics, mass, contacts, joint motion and hold drift.

Run from the repository root:  python scripts/check_model.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_ARM = 7


def fk_error(model, data, cad):
    """Largest body position error (m) against the poses measured in Fusion 360."""
    ref = cad["fk_reference"]
    bodies = list(ref[0]["world_T_component_cm"])
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    zero_pos = {b: data.body(b).xpos.copy() for b in bodies}
    zero_inv = {b: np.linalg.inv(np.reshape(ref[0]["world_T_component_cm"][b], (4, 4))) for b in bodies}
    worst = 0.0
    for pose in ref:
        for name, deg in pose["q_deg"].items():
            data.joint(name).qpos = math.radians(deg)
        mujoco.mj_forward(model, data)
        for b in bodies:
            moved = np.reshape(pose["world_T_component_cm"][b], (4, 4)) @ zero_inv[b]
            expected = moved[:3, :3] @ zero_pos[b] + moved[:3, 3] / 100
            worst = max(worst, float(np.abs(expected - data.body(b).xpos).max()))
    return worst


def move(model, data, target, seconds):
    start = data.ctrl.copy()
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        a = (i + 1) / steps
        data.ctrl[:] = start + (target - start) * a * a * (3 - 2 * a)
        mujoco.mj_step(model, data)


def hold(model, data, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "rivet.xml"))
    data = mujoco.MjData(model)
    cad = json.loads((ROOT / "assets" / "cad_export.json").read_text())
    results = []

    def check(label, value, limit, unit):
        ok = value <= limit
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {label:<42} {value:.3g} {unit} (limit {limit:g})")

    check("FK error vs Fusion", fk_error(model, data, cad) * 1000, 0.01, "mm")
    links = cad["links"]
    cad_mass = sum(v["mass_kg"] * (3 if k.startswith("finger") else 1) for k, v in links.items())
    check("mass error vs Fusion", abs(model.body_mass.sum() - cad_mass) * 1000, 0.1, "g")

    for k in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, k)
        mujoco.mj_forward(model, data)
        check(f"contacts at '{model.key(k).name}'", data.ncon, 0, "")

    for j in range(model.njnt):
        name = model.joint(j).name
        for side, bound in zip(("min", "max"), model.jnt_range[j]):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            target = np.zeros(model.nu)
            target[j] = 0.5 * bound
            move(model, data, target, 2.5)
            hold(model, data, 1.0)
            error = math.degrees(abs(data.qpos[j] - target[j]))
            check(f"{name} to 50% of {side}", error, 0.5 if j < N_ARM else 1.0, "deg")

    mujoco.mj_resetDataKeyframe(model, data, 0)
    move(model, data, model.key("far_reach").ctrl.copy(), 3.0)
    hold(model, data, 1.0)
    start = data.qpos.copy()
    hold(model, data, 60.0)
    check("60 s drift at 'far_reach'", math.degrees(np.abs(data.qpos - start).max()), 1.0, "deg")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
