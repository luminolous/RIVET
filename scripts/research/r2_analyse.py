"""Analyse the 28 policies of study R2 by the rules of the plan (Sections 3 to 5), and nothing else.

Reads `outputs/research/r2/`. Writes `analysis/` there: `policies.csv`, `result.json` and `report.md`.
It runs once, after all policies are evaluated: python scripts/research/r2_analyse.py
"""

import argparse
import csv
import json
import sys
from itertools import product

import numpy as np
from analyse_stage_a import (
    ROUNDING,
    blocked_contrasts,
    compare_scenes,
    describe_commits,
    interval,
    markdown_table,
    measure_policy,
)
from r2_study import (
    SIGHTS,
    TrainingState,
    decided_joint_noise,
    main_policies,
    read_broken_trainings,
    results,
    run_name,
    settings,
    unused_seeds,
    whole_folder,
    write_provenance,
)
from response import check_instrument, followed_m
from run_checks import read_course, read_scenes
from study import check_repository

SLOWED = "slowed"
NOT_IN_MM = "R lower, not confirmed in millimetres"
RULED_OUT = "relevant slowing ruled out"
OPEN_SIZE = "slowing shown, relevance undecided"
UNDECIDED = "undecided"
STATUSES = (SLOWED, NOT_IN_MM, RULED_OUT, OPEN_SIZE, UNDECIDED)
TITLES = {"exact": "Exact places", "finders": "Finders"}
CHECKS = {
    "common_divisor": "one common divisor for both policies of a pair",
    "far_only": "without scenes that came near before step 10",
    "good_estimates_only": "without scenes with an estimate more than 20 mm off",
    "analysis_of_variance": "analysis of variance with the seed as block",
}


def judge_slowing(response, followed, limit):
    """Status of one kind of sight by the table in Section 3. There is always exactly one.

    `response` is the interval of the differences of R (G), `followed` that of C - N in millimetres (M).
    """
    lower, lower_mm = response["high"] < 0, followed["high"] < 0
    if lower and response["mean"] <= -limit + ROUNDING:
        return SLOWED if lower_mm else NOT_IN_MM
    if response["low"] > -limit:
        return RULED_OUT
    return OPEN_SIZE if lower and lower_mm else UNDECIDED


def describe_status(status, response):
    """The status in words, with its direction where there is one."""
    if status == RULED_OUT and response["high"] < 0:
        return f"{status}; a smaller slowing is shown"
    if response["low"] > 0:
        return f"{status}; speeds make the reaction faster"
    if status == OPEN_SIZE:
        return f"{status}: speeds slow the reaction, only the size is open"
    return status


def read_h1(statuses, validity, single_claims):
    """The reading of H1, and what must stand next to it. `statuses` holds only the valid kinds of sight.

    `single_claims` tells for each kind whether its wider intervals of G and M lie below 0.
    """
    lines = []
    if not all(validity[sight]["valid"] for sight in SIGHTS):
        reading = "not tested"
    elif all(statuses[sight] == SLOWED for sight in SIGHTS):
        reading = "supported"
    elif any(statuses[sight] == RULED_OUT for sight in SIGHTS):
        reading = "refuted"
        lines.append("With at least one kind of good sight, a slowing of 0.15 or more is ruled out")
    else:
        reading = "undecided"
    slowed = [sight for sight, status in statuses.items() if status == SLOWED]
    if reading != "supported":
        for sight in slowed:
            claim = "speeds slow the reaction" if single_claims[sight] else "only a hint that speeds slow the reaction"
            lines.append(f"{TITLES[sight]} alone: {claim}")
    for sight, status in statuses.items():
        if status == OPEN_SIZE:
            confirmed = "also lie" if single_claims[sight] else "do not both lie"
            lines.append(
                f"{TITLES[sight]}: speeds slow the reaction; whether by a relevant amount is undecided. "
                f"The wider intervals for a single claim {confirmed} below 0"
            )
    return reading, lines


def judge_success(part, limit):
    """Status of H2 for one kind of sight and run, from the interval of the differences in points."""
    if part["high"] < 0 and part["mean"] <= -limit + ROUNDING:
        return "drop"
    if part["low"] > 0 and part["mean"] >= limit - ROUNDING:
        return "rise"
    return "relevant drop ruled out" if part["low"] > -limit else "undecided"


def judge_validity(solved, points, whole):
    """Whether one kind of sight can be read. Plan: Section 5.

    `solved` holds the share of solved scenes by run, as group x seed. `points` are the answers of
    `check_instrument`, as group -> list over the seeds.
    """
    checks, (low, high) = whole["checks"], whole["analysis"]["readable_solved"]

    def means(number):
        return [np.mean([p[name]["value"] for p in group for name in p if name[0] == number]) for group in points]

    def every(number):
        return all(p[name]["met"] for group in points for p in group for name in p if name[0] == number)

    found = {
        "one group can do the task": bool(solved["O"].mean(1).max() >= checks["solved"] - ROUNDING),
        "the correction can be followed": bool(min(means("4")) >= checks["reach"] - ROUNDING),
        "C and N are equal before the correction": every("1"),
        "the arm is in motion at the correction": bool(min(means("2")) >= checks["moving_share"] - ROUNDING),
        "the hand is far until the measured step": bool(min(means("3")) >= checks["far_share"] - ROUNDING),
    }
    readable = {
        run: bool(((share.mean(1) >= low - ROUNDING) & (share.mean(1) <= high + ROUNDING)).any())
        for run, share in solved.items()
    }
    return {"valid": all(found.values()), "conditions": found, "success_can_be_read": readable}


def pair_numbers(without, with_speeds, whole):
    """What needs the hand paths of both policies of a pair: R without some scenes, and with one divisor."""
    step, near_m = whole["correction"]["measured_step"], whole["sight"]["near_m"]
    worst_m, change = whole["analysis"]["estimate_error_m"], whole["correction"]["step"]
    followed, possible = ([followed_m(c, run)[:, step] for c in (without, with_speeds)] for run in "CO")

    def difference(scenes):
        if not scenes.any():
            return float("nan")
        first, second = (f[scenes].mean() / p[scenes].mean() for f, p in zip(followed, possible))
        return float(second - first)

    far = np.ones(len(without["seeds"]), bool)
    good = far.copy()
    for course, run in product((without, with_speeds), "OCN"):
        far &= (course[f"{run}/distance_m"][:, :step] > near_m).all(1)
        good &= (course[f"{run}/estimate_error_m"][:, [0, change]] <= worst_m).all(1)
    divisor = np.mean([p.mean() for p in possible])
    return {
        "common_divisor": float((followed[1].mean() - followed[0].mean()) / divisor),
        "far_only": difference(far),
        "good_estimates_only": difference(good),
        "scenes_far": int(far.sum()),
        "scenes_with_good_estimates": int(good.sum()),
    }


def other_readings(checks, followed, statuses, limit):
    """Checks of Section 4 that give a kind of sight another status than the main test. They never decide."""
    found = []
    for (sight, name), part in checks.items():
        if sight not in statuses:
            continue
        if not np.isfinite([part["mean"], part["low"], part["high"]]).all():
            found.append(f"{TITLES[sight]}, {CHECKS[name]}: cannot be computed")
            continue
        status = judge_slowing(part, followed[sight], limit)
        if status != statuses[sight]:
            found.append(f"{TITLES[sight]}, {CHECKS[name]}: {status}, in the main test {statuses[sight]}")
    return found


def read_success(success, validity, statuses, limit):
    """H2 in words, for each kind of sight that is valid."""
    found, status = [], {}
    for sight in statuses:
        drops, readable = [], []
        for run in "OC":
            if not validity[sight]["success_can_be_read"][run]:
                found.append(f"{TITLES[sight]}, run {run}: success cannot be read")
                continue
            readable.append(run)
            status[f"{sight}_{run}"] = judged = judge_success(success[sight, run], limit)
            found.append(f"{TITLES[sight]}, run {run}: {judged}")
            drops += [run] * (judged == "drop")
        if drops:
            found.append(f"{TITLES[sight]}: speeds harm success, in run {' and '.join(drops)}")
            if drops == ["O"]:
                found.append(f"{TITLES[sight]}: the drop is in O alone, which the reaction does not explain")
        elif readable and statuses[sight] in (SLOWED, OPEN_SIZE):
            where = "" if len(readable) == 2 else f" in run {readable[0]}"
            found.append(
                f"{TITLES[sight]}: speeds slow the reaction to a corrected reading; no drop in success was shown{where}"
            )
    return found, status


def count_hidden(policies, seeds):
    """Q3 across the pairs: in how many do speeds lower R, and what do cheaper signs say there?"""
    signs = {"validation_loss": -1, "step_7_target_error_mm": -1, "step_7_swap_followed": 1}
    rows = []
    for sight in SIGHTS:
        pairs = [(policies[sight, False, seed], policies[sight, True, seed]) for seed in seeds]
        lower = [b["response"] < a["response"] for a, b in pairs]
        for name, better in signs.items():
            looks_better = [better * (b[name] - a[name]) > 0 for a, b in pairs]
            both = sum(x and y for x, y in zip(lower, looks_better))
            rows.append({"sight": sight, "sign": name, "pairs": len(pairs), "lower_R": sum(lower),
                         "looks_better_with_speeds": sum(looks_better), "both": both})  # fmt: skip
    return rows


def analyse(policies, courses, whole):
    """Everything that is tested. `policies` holds numbers and `courses` hand paths by (sight, speeds, seed)."""
    limits, seeds = whole["analysis"], whole["seeds"]

    def grid(sight, name):
        return np.array([[policies[sight, speeds, seed][name] for seed in seeds] for speeds in (False, True)])

    def differences(sight, name):
        without, with_speeds = grid(sight, name)
        return with_speeds - without

    validity = {
        sight: judge_validity(
            {run: grid(sight, f"solved_{run}") for run in "OC"},
            [[check_instrument(courses[sight, speeds, seed], whole) for seed in seeds] for speeds in (False, True)],
            whole,
        )
        for sight in SIGHTS
    }
    level, wide, limit = limits["interval"], limits["single_interval"], limits["relevant_response"]
    response = {sight: interval(differences(sight, "response"), level) for sight in SIGHTS}
    followed = {sight: interval(differences(sight, "followed_mm"), level) for sight in SIGHTS}
    single = {
        sight: all(interval(differences(sight, name), wide)["high"] < 0 for name in ("response", "followed_mm"))
        for sight in SIGHTS
    }
    valid = [sight for sight in SIGHTS if validity[sight]["valid"]]
    statuses = {sight: judge_slowing(response[sight], followed[sight], limit) for sight in valid}
    reading, lines = read_h1(statuses, validity, single)

    pairs = {
        (sight, seed): pair_numbers(courses[sight, False, seed], courses[sight, True, seed], whole)
        for sight, seed in product(SIGHTS, seeds)
    }
    checks = {}
    for sight, name in product(SIGHTS, ("common_divisor", "far_only", "good_estimates_only")):
        if name != "good_estimates_only" or sight == "finders":
            checks[sight, name] = interval([pairs[sight, seed][name] for seed in seeds], level)
    blocked = blocked_contrasts(np.concatenate([grid(sight, "response") for sight in SIGHTS]), level)
    checks["exact", "analysis_of_variance"], checks["finders", "analysis_of_variance"] = blocked["at_0"], blocked["at_40"]

    success = {
        (sight, run): interval(100 * differences(sight, f"solved_{run}"), limits["success_interval"])
        for sight, run in product(SIGHTS, "OC")
    }
    success_lines, success_status = read_success(success, validity, statuses, limits["relevant_points"])
    return {
        "validity": validity,
        "h1": reading,
        "h1_lines": lines,
        "status": {sight: describe_status(status, response[sight]) for sight, status in statuses.items()},
        "other_readings": other_readings(checks, followed, statuses, limit),
        "h2": success_lines,
        "h2_status": success_status,
        "response": response,
        "followed_mm": followed,
        "single_claim_possible": single,
        "checks": {f"{sight}: {CHECKS[name]}": part for (sight, name), part in checks.items()},
        "negative_seeds": {sight: sum(v < 0 for v in response[sight]["seeds"]) for sight in SIGHTS},
        "spread_of_difference": {sight: float(np.std(response[sight]["seeds"], ddof=1)) for sight in SIGHTS},
        "difference_between_sights": response["finders"]["mean"] - response["exact"]["mean"],
        "success_points": {f"{sight}, run {run}": part for (sight, run), part in success.items()},
        "pairs": {f"{sight}, seed {seed}": numbers for (sight, seed), numbers in pairs.items()},
        "signs": count_hidden(policies, seeds),
    }


def describe_interval(part, digits=3):
    return f"{part['mean']:.{digits}f}", f"{part['low']:.{digits}f} to {part['high']:.{digits}f}"


def name_of(sight, speeds):
    return f"{TITLES[sight]}, {'with' if speeds else 'without'} speeds"


def write_report(result, policies, whole):
    """The results in words and tables: first every policy, then every seed, then the means."""
    seeds, noise = whole["seeds"], result["joint_noise_rad"]
    lines = ["# R2, results of the analysis script", ""]
    lines += [f"All policies were trained {'with a joint error of 0.02 rad' if noise else 'without joint error'}."]
    words = "trained with a joint error of 0.02 rad" if noise else "trained without joint error"
    if noise:
        lines += ["This disturbance itself may have caused or weakened an effect."]
    lines += ["The hypothesis came from numbers of R1. No model or scene of R1 is in these results.", ""]
    lines += [f"**H1 (speeds slow the reaction with both kinds of good sight): {result['h1']}** ({words}).", ""]
    lines += [f"- {TITLES[sight]}: {status} ({words})" for sight, status in result["status"].items()]
    lines += [f"- {line} ({words})" for line in result["h1_lines"]]
    for sight, found in result["validity"].items():
        failed = [name for name, met in found["conditions"].items() if not met]
        if failed:
            lines.append(f"- {TITLES[sight]}: **invalid**, no status. Not met: {'; '.join(failed)}")
    lines += ["", "**H2 (success).**", "", *([f"- {line} ({words})" for line in result["h2"]] or ["- Nothing can be read"])]
    lines += ["", "**Checks that point to another reading.** The main test decides.", ""]
    lines += [f"- {line}" for line in result["other_readings"]] or ["- None"]

    lines += ["", "## Every policy", ""]
    rows = []
    for (sight, speeds), seed in product(product(SIGHTS, (False, True)), seeds):
        p = policies[sight, speeds, seed]
        cells = [name_of(sight, speeds), seed, f"{p['response']:.3f} ({p['response_low']:.3f} to {p['response_high']:.3f})"]
        cells += [f"{p['followed_mm']:.1f}", f"{p['possible_mm']:.1f}"]
        for run in "OC":
            low, high = (100 * p[f"solved_{run}_{end}"] for end in ("low", "high"))
            cells.append(f"{100 * p[f'solved_{run}']:.1f}% ({low:.0f} to {high:.0f})")
        rows.append([*cells, f"{p['validation_loss']:.4f}", f"{p['training_loss']:.4f}"])
    titles = ["Policy", "Seed", "R", "C - N (mm)", "O - N (mm)", "Solved O", "Solved C", "Validation loss", "Training loss"]
    lines += markdown_table(titles, rows)
    lines += ["", "The intervals of a single policy cover the choice of scenes only."]

    lines += ["", "## With speeds minus without", ""]
    rows = []
    for sight in SIGHTS:
        for title, part, digits in (
            ("R", result["response"][sight], 3),
            ("C - N (mm)", result["followed_mm"][sight], 2),
            *((f"Solved {run} (points)", result["success_points"][f"{sight}, run {run}"], 1) for run in "OC"),
        ):
            each = ", ".join(f"{v:.{digits}f}" for v in part["seeds"])
            rows.append([TITLES[sight], title, each, *describe_interval(part, digits)])
    lines += markdown_table(["Sight", "Measure", "Each seed", "Mean", "Interval"], rows)
    limits = whole["analysis"]
    lines += ["", f"Intervals: {100 * limits['interval']:g}% for R and C - N, {100 * limits['success_interval']:g}% for success."]
    for sight in SIGHTS:
        spread, below = result["spread_of_difference"][sight], result["negative_seeds"][sight]
        lines += [f"{TITLES[sight]}: spread of the difference in R {spread:.3f}; below 0 in {below} of {len(seeds)} seeds."]

    lines += [f"The difference in R was {result['difference_between_sights']:+.3f} with finders against exact places. This is"]
    lines += ["not tested: the two kinds of sight differ in more than sight."]

    lines += ["", "## Checks of the main test", ""]
    rows = [[name, *describe_interval(part)] for name, part in result["checks"].items()]
    lines += markdown_table(["Difference in R", "Mean", "Interval"], rows)
    rows = [[n, p["scenes_far"], p["scenes_with_good_estimates"]] for n, p in result["pairs"].items()]
    lines += ["", *markdown_table(["Pair", "Scenes far until step 10", "Scenes with good estimates"], rows)]

    lines += ["", "## Validity", ""]
    for sight, found in result["validity"].items():
        lines += [f"- {TITLES[sight]}: {name}: {'yes' if met else 'NO'}" for name, met in found["conditions"].items()]
        for run, met in found["success_can_be_read"].items():
            lines.append(f"- {TITLES[sight]}: success can be read in run {run}: {'yes' if met else 'NO'}")

    lines += ["", "## Course of the reaction (means of the seeds, described only)", ""]
    first, last = whole["correction"]["course_steps"]
    names = {f"R at step {s}": f"response_step_{s}" for s in range(first, last + 1)}
    names |= {"Fastest joint at step 5 (rad/s)": "speed_at_change_rad_s", "Way done at step 5 (mm)": "moved_at_change_mm"}
    conditions = list(product(SIGHTS, (False, True)))
    rows = [[t, *(f"{np.mean([policies[*c, s][n] for s in seeds]):.3g}" for c in conditions)] for t, n in names.items()]
    lines += markdown_table(["", *(name_of(*c) for c in conditions)], rows)

    lines += ["", "## Q3, exploratory: what do cheaper signs say?", ""]
    lines += ["Within each condition, policies from the lowest to the highest validation loss:", ""]
    rows = []
    for condition in conditions:
        for seed in sorted(seeds, key=lambda s: policies[*condition, s]["validation_loss"]):
            p = policies[*condition, seed]
            cells = [f"{p['validation_loss']:.4f}", f"{p['response']:.3f}", *(f"{100 * p[f'solved_{r}']:.1f}%" for r in "OC")]
            cells += [f"{p['step_7_target_error_mm']:.1f}", f"{p['step_7_swap_followed']:.2f}"]
            rows.append([name_of(*condition), seed, *cells])
    titles = ["Policy", "Seed", "Validation loss", "R", "Solved O", "Solved C", "Target error at step 7 (mm)", "Swap followed at step 7"]
    lines += markdown_table(titles, rows)
    lines += ["", "Across the pairs. A high count was expected beforehand for the loss and proves little (Section 4):", ""]
    titles = ["Sight", "Sign", "Pairs", "Speeds lower R", "Sign looks better with speeds", "Both"]
    lines += markdown_table(titles, [[TITLES[r["sight"]], *list(r.values())[1:]] for r in result["signs"]])

    lines += ["", "## Single pairs on the same scenes", "", "About the choice of scenes only, not about the method.", ""]
    rows = [[n, p["only_first"], p["only_second"], f"{p['p']:.3g}"] for n, p in result["scene_by_scene"].items()]
    lines += markdown_table(["Pair", "Only without", "Only with", "McNemar p"], rows)

    lines += ["", "## Trainings that failed or were broken off", ""]
    broken = [list(row.values()) for row in result["broken_trainings"]]
    lines += markdown_table(["Noted", "Training", "Kind", "Reason", "Folder", "State since"], broken) if broken else ["None."]
    lines += ["", "## How good the finders' places are", ""]
    errors = result["estimate_errors"]
    lines += markdown_table(["Recorded moves", *next(iter(errors.values()))], [
        [name, *(f"{v:.3g}" for v in part.values())] for name, part in errors.items()
    ])  # fmt: skip
    lines += ["", *describe_commits(result["commits"])]
    return "\n".join(lines) + "\n"


def read_policy(folder, whole):
    """Numbers, hand paths, solved scenes and commits of one policy. Refuses runs that were not committed."""
    commits = {}
    for part, name in ((folder, "training"), (folder / "scenes", "evaluation"), (folder / "offline", "offline")):
        made = json.loads((part / "provenance.json").read_text(encoding="utf-8"))
        if made["uncommitted_changes"]:
            raise SystemExit(f"{part} was made with changes that are not committed")
        if made["study"] != whole:
            raise SystemExit(f"{part} was made with another config")
        commits[name] = made["git_commit"]
    course, solved = read_course(folder / "scenes"), read_scenes(folder / "scenes")
    if course["seeds"].tolist() != list(unused_seeds(whole["scene_sets"]["main"])):
        raise SystemExit(f"{folder} was not evaluated on the scenes of the plan")
    numbers = measure_policy(course, solved, whole)
    with (folder / "validation.csv").open(newline="", encoding="utf-8") as file:
        last = list(csv.DictReader(file))[-1]
    numbers |= {"validation_loss": float(last["loss"]), "training_loss": float(last["training_loss"])}
    offline = json.loads((folder / "offline" / "offline.json").read_text(encoding="utf-8"))
    numbers |= {f"{step}_{key}": value for step, part in offline.items() for key, value in part.items()}
    return numbers, course, solved, commits


def main():
    argparse.ArgumentParser(description="Analyse study R2").parse_args()
    check_repository(trial=False)
    whole, noise = settings(), decided_joint_noise()
    folders = {policy: results("main", run_name(*policy, noise)) for policy in main_policies()}
    missing = [f.name for f in folders.values() if not (f / "scenes").exists() or not (f / "offline").exists()]
    missing += [f.name for f in folders.values() if TrainingState(f).read() != "finished"]
    if missing:
        raise SystemExit(f"not complete: {', '.join(dict.fromkeys(missing))}")
    read = {policy: read_policy(folder, whole) for policy, folder in folders.items()}
    policies = {policy: part[0] for policy, part in read.items()}
    result = analyse(policies, {policy: part[1] for policy, part in read.items()}, whole)
    result["joint_noise_rad"] = noise
    result["commits"] = {folders[policy].name: part[3] for policy, part in read.items()}
    result["scene_by_scene"] = {
        f"{TITLES[sight]}, seed {seed}, run {run}": compare_scenes(
            read[sight, False, seed][2][run], read[sight, True, seed][2][run]
        )
        for sight, seed, run in product(SIGHTS, whole["seeds"], "OC")
    }
    result["broken_trainings"] = read_broken_trainings(results("states") / "broken_trainings.csv")
    result["estimate_errors"] = json.loads((results("estimates") / "errors.json").read_text(encoding="utf-8"))
    report = write_report(result, policies, whole)
    with whole_folder(results("analysis")) as folder:
        (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (folder / "report.md").write_text(report, encoding="utf-8")
        with (folder / "policies.csv").open("w", newline="", encoding="utf-8") as file:
            rows = [{"sight": p[0], "speeds": p[1], "seed": p[2], **numbers} for p, numbers in policies.items()]
            writer = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        write_provenance(folder, [f / "scenes" / "course.npz" for f in folders.values()])
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
