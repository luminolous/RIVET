"""Map where on the bench the hand can point straight down, and save the map as an image.

A grid point counts for a hand roll if inverse kinematics finds an arm pose without contact.
Only the pose is checked, not the way to it. Needs matplotlib:  pip install -e ".[plot]"
Run from any folder:  python scripts/map_reach.py [--spacing 0.025] [--jobs 8] [--output FILE]
"""

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch, Rectangle

from check_ik import RADIUS_RANGE_M, TARGET_HEIGHT_M, place_arm
from rivet.control import IkSolver, downward_rotation
from rivet.sim import Robot

ROOT = Path(__file__).resolve().parents[1]
SCENE = "scenes/bench_empty.xml"
UNREACHED = "#ececec"
# One hue from light to dark: more reachable rolls are darker.
RAMP = ("#84b9f3", "#0e3d7e")
TEXT, MUTED, BAND = "#191919", "#666666", "#f47230"

_solver, _robot, _ready = None, None, None  # one set per worker process


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def start_worker():
    global _solver, _robot, _ready
    _solver = IkSolver(load_config("ik.yaml"))
    _robot = Robot(SCENE)
    _ready = _robot.arm_positions_rad


def count_rolls(job):
    """How many of the hand rolls are reachable without contact at one grid point."""
    x, y, roll_count = job
    reached = 0
    for roll in np.arange(roll_count) * 2 * math.pi / roll_count:
        solution = _solver.solve_goal([x, y, TARGET_HEIGHT_M], downward_rotation(roll), _ready)
        if solution is not None:
            place_arm(_robot, solution.arm_positions_rad)
            reached += _robot.data.ncon == 0
    return reached


def bench_outline():
    """Left, right, back and front edge of the bench top."""
    geom = Robot(SCENE).model.geom("bench_top")
    (x, y, _), (half_x, half_y, _) = geom.pos, geom.size
    return x - half_x, x + half_x, y - half_y, y + half_y


def cell_centres(low, high, spacing):
    count = round((high - low) / spacing)
    return low + (np.arange(count) + 0.5) * (high - low) / count


def draw(counts, roll_count, outline, output):
    left, right, back, front = outline
    mix = np.linspace(0, 1, roll_count)[:, None]
    ends = [np.array(matplotlib.colors.to_rgb(c)) for c in RAMP]
    colors = [UNREACHED, *((1 - mix) * ends[0] + mix * ends[1])]

    figure, axes = plt.subplots(figsize=(10, 5.5), dpi=150, layout="constrained")
    axes.imshow(
        counts,
        extent=(left, right, back, front),
        origin="lower",
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=roll_count + 0.5,
        interpolation="nearest",
    )
    bench = Rectangle((left, back), right - left, front - back, fill=False, edgecolor=MUTED, linewidth=1)
    axes.add_patch(bench)
    for radius in RADIUS_RANGE_M:
        circle = Circle((0, 0), radius, fill=False, edgecolor=BAND, linewidth=2)
        axes.add_patch(circle)
        circle.set_clip_path(bench)
    axes.plot(0, 0, marker="o", markersize=9, color=TEXT, markeredgecolor="white", markeredgewidth=2)
    axes.annotate("robot base", (0, 0), xytext=(0, 12), textcoords="offset points", ha="center", color=TEXT)

    handles = [
        Patch(color=color, label=f"{n} of {roll_count} hand rolls" if n else "not reachable")
        for n, color in enumerate(colors)
        if n in counts or n in (0, roll_count)
    ]
    low, high = RADIUS_RANGE_M
    handles.append(plt.Line2D([], [], color=BAND, linewidth=2, label=f"placement band, {low:.2f} to {high:.2f} m"))
    figure.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, labelcolor=TEXT)
    axes.set(
        xlabel="x (m), toward the user's left",
        ylabel="y (m), toward the user",
        xlim=(left - 0.02, right + 0.02),
        ylim=(back - 0.02, front + 0.02),
    )
    axes.set_title(
        f"Where the hand reaches straight down, {1000 * TARGET_HEIGHT_M:.0f} mm above the bench",
        loc="left",
        color=TEXT,
    )
    axes.tick_params(colors=MUTED)
    axes.spines[:].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)


def main():
    config = load_config("motion.yaml")["reach_map"]
    parser = argparse.ArgumentParser(description="Reach map of the bench")
    parser.add_argument("--spacing", type=float, default=config["grid_spacing_m"], help="grid spacing in metres")
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "images" / "reach_map.png")
    args = parser.parse_args()

    outline = bench_outline()
    xs = cell_centres(*outline[:2], args.spacing)
    ys = cell_centres(*outline[2:], args.spacing)
    roll_count = config["roll_count"]
    jobs = [(x, y, roll_count) for y in ys for x in xs]
    with ProcessPoolExecutor(args.jobs, initializer=start_worker) as pool:
        counts = np.array(list(pool.map(count_rolls, jobs, chunksize=8))).reshape(len(ys), len(xs))

    radii = np.hypot(*np.meshgrid(xs, ys))
    everywhere = counts == roll_count
    band = (radii >= RADIUS_RANGE_M[0]) & (radii <= RADIUS_RANGE_M[1])
    print(f"grid points               {counts.size}, {len(xs)} x {len(ys)}, {roll_count} rolls each")
    print(f"reachable with any roll   {100 * (counts > 0).mean():.1f}% of the bench")
    print(f"reachable with all rolls  {100 * everywhere.mean():.1f}% of the bench")
    print(f"placement band, all rolls {everywhere[band].sum()}/{band.sum()} grid points")
    if (counts > 0).any():
        reached = radii[counts > 0]
        print(f"radius of reached points  {reached.min():.3f} to {reached.max():.3f} m")
    draw(counts, roll_count, outline, args.output)
    print(f"map saved to {args.output}")


if __name__ == "__main__":
    main()
