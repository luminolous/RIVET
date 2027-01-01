"""The main measure: which share of a correction the hand follows. Plan: Section 2.5."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def followed_m(course: Mapping[str, np.ndarray], better: str) -> np.ndarray:
    """How much further the hand is along the correction than in run N, as scenes x steps.

    `better` is the run to compare with N. The correction points against the error.
    """
    apart = (course[f"{better}/hand_m"] - course["N/hand_m"])[..., :2]
    return -(apart * course["N/direction"][:, None]).sum(-1)


def response(course: Mapping[str, np.ndarray], scenes: np.ndarray | slice = slice(None)) -> dict[str, np.ndarray]:
    """R for every step, with its two parts in metres. `scenes` picks some of the scenes, also repeatedly."""
    followed = followed_m(course, "C")[scenes].mean(0)
    possible = followed_m(course, "O")[scenes].mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"followed_m": followed, "possible_m": possible, "share": followed / possible}


def resampled(course: Mapping[str, np.ndarray], step: int, count: int, seed: int = 0) -> np.ndarray:
    """R at one step for scenes that are drawn again `count` times."""
    followed, possible = (followed_m(course, run)[:, step] for run in "CO")
    picks = np.random.default_rng(seed).integers(len(followed), size=(count, len(followed)))
    return followed[picks].mean(1) / possible[picks].mean(1)


def check_instrument(course: Mapping[str, np.ndarray], study: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The five points of Section 2.6 for one policy. Each has a value, a limit and whether it is met."""
    checks, correction = study["checks"], study["correction"]
    change, measured = correction["step"], correction["measured_step"]
    runs = [key.removesuffix("/hand_m") for key in course if key.endswith("/hand_m")]

    def apart(first: str, second: str, steps: Any) -> float:
        return float(np.linalg.norm(course[f"{first}/hand_m"] - course[f"{second}/hand_m"], axis=-1)[:, steps].max())

    points = {"1 same before the correction (m)": (apart("C", "N", slice(change + 1)), checks["same_before_m"], "max")}
    if "N_again" in runs:
        points["1 repeated run (m)"] = apart("N", "N_again", measured), checks["repeat_m"], "max"
    moving = min(float((course[f"{r}/fastest_rad_s"][:, change] >= checks["moving_rad_s"]).mean()) for r in runs)
    points["2 share of scenes in motion"] = moving, checks["moving_share"], "min"
    near_m = study["sight"]["near_m"]
    far = min(float((course[f"{r}/distance_m"][:, : measured + 1] > near_m).all(1).mean()) for r in runs)
    points["3 share of scenes still far"] = far, checks["far_share"], "min"
    reach = float(response(course)["possible_m"][measured]) / correction["size_m"]
    points["4 possible share of the correction"] = reach, checks["reach"], "min"
    spread = float(resampled(course, measured, study["analysis"]["resamples"]).std(ddof=1))
    points["5 standard error of R"] = spread, checks["response_error"], "max"
    return {
        name: {"value": value, "limit": limit, "met": bool(value <= limit if kind == "max" else value >= limit)}
        for name, (value, limit, kind) in points.items()
    }
