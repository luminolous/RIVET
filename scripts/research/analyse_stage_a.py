"""Analyse the 20 policies of stage A by the rules of the plan (Sections 3, 4 and 6), and nothing else.

Reads `outputs/research/r1/a/` and the verdict of check 2. Writes `analysis/` next to them: `policies.csv`,
`result.json` and `report.md`. Run from any folder:
python scripts/research/analyse_stage_a.py [--joint-noise]
"""

import argparse
import csv
import json
import sys
from itertools import product

import numpy as np
from response import resampled, response
from run_checks import read_course, read_scenes
from scipy import stats
from study import check_repository, results_folder, run_name, study, write_provenance

# The four conditions: error during training (m) and whether the policy reads joint speeds.
EXACT, EXACT_SPEEDS, WRONG, WRONG_SPEEDS = (0.0, False), (0.0, True), (0.04, False), (0.04, True)
CONDITIONS = (EXACT, EXACT_SPEEDS, WRONG, WRONG_SPEEDS)
CONTRASTS = {
    "at_0": np.array([-1, 1, 0, 0]),
    "at_40": np.array([0, 0, -1, 1]),
    "difference": np.array([1, -1, -1, 1]),
}
"""With speeds minus without, at each level, and the level of 40 mm minus that of 0 mm."""
REQUIRED = ("exact_policies_work", "correction_can_be_followed")
"""Without these, stage A is invalid. The third finding of `judge_validity` only concerns success."""


def interval(values, level):
    """Mean of a few values with its two-sided t interval."""
    values = np.asarray(values, float)
    mean, error = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
    half = stats.t.ppf(0.5 + level / 2, len(values) - 1) * error
    return {"mean": float(mean), "low": float(mean - half), "high": float(mean + half), "seeds": values.tolist()}


def contrasts(table, level):
    """The three contrasts of a table of conditions x seeds."""
    return {name: interval(weights @ table, level) for name, weights in CONTRASTS.items()}


def blocked_contrasts(table, level):
    """The same contrasts from an analysis of variance with the seed as block. A check of the main test only."""
    conditions, seeds = table.shape
    rest = table - table.mean(1, keepdims=True) - table.mean(0, keepdims=True) + table.mean()
    freedom = (conditions - 1) * (seeds - 1)
    variance = (rest**2).sum() / freedom
    result = {}
    for name, weights in CONTRASTS.items():
        mean = float(weights @ table.mean(1))
        half = stats.t.ppf(0.5 + level / 2, freedom) * np.sqrt(variance * (weights**2).sum() / seeds)
        result[name] = {"mean": mean, "low": float(mean - half), "high": float(mean + half)}
    return result


def log_odds(solved, count):
    """Keeps 0 and all scenes solved finite."""
    return np.log((solved + 0.5) / (count - solved + 0.5))


def wilson(solved, count, level=0.95):
    found = stats.binomtest(int(solved), int(count)).proportion_ci(level, method="wilson")
    return float(found.low), float(found.high)


def read_results(response_contrasts, corrected, ordinary, limits, validity, check):
    """All rows of the table in Section 3 that apply, as far as Section 6 allows them to be read.

    `corrected` and `ordinary` are the contrasts of success in points, in runs C and O.
    `validity` comes from `judge_validity`, `check` is the verdict of check 2.
    """
    failed = [name.replace("_", " ") for name in REQUIRED if not validity[name]]
    if failed:
        return [f"Stage A is invalid. Not met: {'; '.join(failed)}"]
    small, points = limits["relevant_response"], limits["relevant_points"]
    zero, forty, more = (response_contrasts[name] for name in ("at_0", "at_40", "difference"))
    found = []
    supported = forty["high"] < 0 and more["high"] < 0 and forty["mean"] <= -small and more["mean"] <= -small
    if supported:
        found.append("H1 supported: speeds slow the reaction after training with a wrong reading")
    if forty["low"] > -small:
        found.append("H1 refuted: no relevant slowing at 40 mm")
    if more["low"] > -small and forty["high"] < 0:
        found.append("H1 refuted in its second part: the slowing does not depend on the sight")
    if zero["high"] < 0 and zero["mean"] <= -small:
        found.append("H2 refuted: speeds slow the reaction with exact places too")
    if forty["low"] > 0:
        found.append("Wrong direction: speeds speed the reaction up")
    readable = validity["success_can_be_read"]
    harmed = [
        run for run, part in (("C", corrected), ("O", ordinary))
        if readable and part["at_40"]["high"] < 0 and part["at_40"]["mean"] <= -points
    ]  # fmt: skip
    if harmed:
        found.append(f"Harm at 40 mm, in run {' and '.join(harmed)}")
        if corrected["difference"]["high"] < 0 and corrected["at_0"]["low"] > -points:
            weak = check["may_be_called_weak_sight"]
            words = "'only when sight is weak' may be said" if weak else "but 40 mm must not be called weak sight"
            found.append(f"H4 supported: {words}")
        if not supported:
            found.append("Speeds lower success for another reason; our explanation is not supported")
    elif supported:
        found.append("Speeds slow the reaction. Nothing is said about harm")
    found = found or ["Undecided"]
    if not readable:
        found.append("Success cannot be read: at 40 mm, both groups lie outside the readable range in run C")
    if not harmed and not check["harm_can_show"]:
        found.append("Check 2 left no room for harm to show. That no harm was found does not mean that there is none")
    return found


def judge_validity(table, limits, reach):
    """Section 6: is the stage valid, and can success be read? `table` holds conditions x seeds."""
    ordinary, corrected = table["solved_O"].mean(1), table["solved_C"].mean(1)
    low, high = limits["readable_solved"]
    return {
        "exact_policies_work": bool(ordinary[:2].max() >= limits["valid_solved"]),
        "correction_can_be_followed": bool((table["possible"].mean(1) >= reach).all()),
        "success_can_be_read": bool(((corrected[2:] >= low) & (corrected[2:] <= high)).any()),
    }


def measure_policy(course, solved, settings):
    """All numbers of one policy that the analysis needs."""
    correction, limits = settings["correction"], settings["analysis"]
    step, size = correction["measured_step"], correction["size_m"]
    near_m = settings["sight"]["near_m"]
    result = response(course)
    again = resampled(course, step, limits["resamples"])
    far = np.ones(len(course["seeds"]), bool)
    for run in "OCN":
        far &= (course[f"{run}/distance_m"][:, : step + 1] > near_m).all(1)
    first, last = correction["course_steps"]
    change = correction["step"]
    numbers = {
        "response": float(result["share"][step]),
        "response_low": float(np.quantile(again, 0.025)),
        "response_high": float(np.quantile(again, 0.975)),
        "followed_mm": 1000 * float(result["followed_m"][step]),
        "possible_mm": 1000 * float(result["possible_m"][step]),
        "possible": float(result["possible_m"][step]) / size,
        "response_far_only": float(response(course, far)["share"][step]) if far.any() else float("nan"),
        "scenes_far": int(far.sum()),
        "speed_at_change_rad_s": float(np.median(course["C/fastest_rad_s"][:, change])),
        "moved_at_change_mm": 1000
        * float(np.median(np.linalg.norm(course["C/hand_m"][:, change] - course["C/hand_m"][:, 0], axis=1))),
    }
    numbers |= {f"response_step_{s}": float(result["share"][s]) for s in range(first, last + 1)}
    for run, scenes in solved.items():
        count, total = sum(scenes.values()), len(scenes)
        numbers |= {f"solved_{run}": count / total, f"scenes_{run}": total}
        numbers[f"solved_{run}_low"], numbers[f"solved_{run}_high"] = wilson(count, total)
    return numbers


def compare_scenes(first, second):
    """Exact McNemar test of two policies on the same scenes. It says nothing about the method."""
    only_first = sum(first[s] and not second[s] for s in first)
    only_second = sum(second[s] and not first[s] for s in first)
    both = only_first + only_second
    p = stats.binomtest(only_first, both).pvalue if both else 1.0
    return {"only_first": only_first, "only_second": only_second, "p": float(p)}


def analyse(policies, settings, check):
    """Everything from Section 4. `policies` holds the numbers by (condition, seed), `check` the verdict of check 2."""
    limits, seeds = settings["analysis"], settings["conditions"]["seeds"]

    def grid(name):
        return np.array([[policies[condition, seed][name] for seed in seeds] for condition in CONDITIONS])

    table = {name: grid(name) for name in ("response", "followed_mm", "response_far_only", "possible")}
    table |= {name: grid(name) for name in ("solved_O", "solved_C", "scenes_O", "scenes_C")}
    level, wide = limits["interval"], limits["success_interval"]
    main = contrasts(table["response"], level)
    success = {run: contrasts(100 * table[f"solved_{run}"], wide) for run in "CO"}
    odds = {
        run: contrasts(log_odds(table[f"solved_{run}"] * table[f"scenes_{run}"], table[f"scenes_{run}"]), wide)
        for run in "CO"
    }
    validity = judge_validity(table, limits, settings["checks"]["reach"])
    return {
        "validity": validity,
        "reading": read_results(main, success["C"], success["O"], limits, validity, check),
        "response": main,
        "success_points": success,
        "spread_between_trainings": {
            name: dict(zip(map(str, CONDITIONS), table[name].std(1, ddof=1).tolist()))
            for name in ("response", "solved_O", "solved_C")
        },
        "checks": {
            "response_by_analysis_of_variance": blocked_contrasts(table["response"], level),
            "negative_seeds": {name: sum(v < 0 for v in part["seeds"]) for name, part in main.items()},
            "followed_mm": contrasts(table["followed_mm"], level),
            "response_far_only": contrasts(table["response_far_only"], level),
            "success_log_odds": odds,
        },
    }


def rank_correlations(policies, seeds):
    """RQ3, as a hint only: ten policies per size of the error."""
    signs = ("validation_loss", "step_7_target_error_mm", "step_7_swap_followed")
    result = {}
    for error, sign, outcome in product((0.0, 0.04), signs, ("response", "solved_O", "solved_C")):
        rows = [policies[(error, speeds), seed] for speeds in (False, True) for seed in seeds]
        values = [[row[name] for row in rows] for name in (sign, outcome)]
        same = any(len(set(part)) == 1 for part in values)
        found = None if same else float(stats.spearmanr(*values).statistic)
        result[f"{round(error * 1000)} mm: {sign} and {outcome}"] = found
    return result


def read_policy(folder, settings):
    """Numbers, course and solved scenes of one policy. Refuses runs that were not committed."""
    for part in (folder, folder / "stage_a", folder / "offline"):
        made = json.loads((part / "provenance.json").read_text(encoding="utf-8"))
        if made["uncommitted_changes"]:
            raise SystemExit(f"{part} was made with changes that are not committed")
        if made["study"] != settings:
            raise SystemExit(f"{part} was made with another config")
    course, solved = read_course(folder / "stage_a"), read_scenes(folder / "stage_a")
    numbers = measure_policy(course, solved, settings)
    with (folder / "validation.csv").open(newline="", encoding="utf-8") as file:
        last = list(csv.DictReader(file))[-1]
    numbers |= {"validation_loss": float(last["loss"]), "training_loss": float(last["training_loss"])}
    offline = json.loads((folder / "offline" / "offline.json").read_text(encoding="utf-8"))
    numbers |= {f"{step}_{key}": value for step, part in offline.items() for key, value in part.items()}
    return numbers, solved


def write_report(result, policies, seeds):
    """The results in words and tables: first every policy, then every seed, then the means."""
    lines = ["# Stage A", "", *[f"- {line}" for line in result["reading"]], "", "Validity:", ""]
    lines += [f"- {name.replace('_', ' ')}: {'yes' if met else 'NO'}" for name, met in result["validity"].items()]
    lines += ["", "| Error (mm) | Speeds | Seed | R | C - N (mm) | O - N (mm) | Solved O | Solved C |", "|" + "---|" * 8]
    for (error, speeds), seed in product(CONDITIONS, seeds):
        p = policies[(error, speeds), seed]
        cells = [round(error * 1000), "yes" if speeds else "no", seed]
        cells += [f"{p['response']:.3f} ({p['response_low']:.3f} to {p['response_high']:.3f})"]
        cells += [f"{p['followed_mm']:.1f}", f"{p['possible_mm']:.1f}"]
        cells += [f"{100 * p[f'solved_{r}']:.1f}% ({100 * p[f'solved_{r}_low']:.0f} to {100 * p[f'solved_{r}_high']:.0f})" for r in "OC"]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", "With speeds minus without:", "", "| Measure | Contrast | Each seed | Mean | Interval |", "|" + "---|" * 5]
    parts = {"R": result["response"], **{f"Solved {r} (points)": p for r, p in result["success_points"].items()}}
    for title, part in parts.items():
        for name, c in part.items():
            each = ", ".join(f"{v:.3g}" for v in c["seeds"])
            lines.append(f"| {title} | {name} | {each} | {c['mean']:.3g} | {c['low']:.3g} to {c['high']:.3g} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Analyse stage A")
    parser.add_argument("--joint-noise", action="store_true", help="the trainings had joint noise, by check 2")
    args = parser.parse_args()
    check_repository(trial=False)
    settings, end = study(), "_joint_noise" if args.joint_noise else ""
    seeds = settings["conditions"]["seeds"]
    target = results_folder("analysis")
    if target.exists():
        raise SystemExit(f"{target} exists already; results are never overwritten")
    verdict = results_folder("verdict_check_2" + end) / "verdict.json"
    check = json.loads(verdict.read_text(encoding="utf-8"))
    folders = {(c, s): results_folder("a", run_name(*c, s) + end) for c, s in product(CONDITIONS, seeds)}
    missing = [f.name for f in folders.values() if not (f / "offline" / "offline.json").exists()]
    if missing:
        raise SystemExit(f"not complete: {', '.join(missing)}")
    read = {key: read_policy(folder, settings) for key, folder in folders.items()}
    policies = {key: numbers for key, (numbers, _) in read.items()}
    result = analyse(policies, settings, check)
    result["harm_could_show_in_check_2"] = check["harm_can_show"]
    result["rank_correlations"] = rank_correlations(policies, seeds)
    result["scene_by_scene"] = {
        f"{round(error * 1000)} mm, seed {seed}, run {run}": compare_scenes(
            read[(error, False), seed][1][run], read[(error, True), seed][1][run]
        )
        for error, seed, run in product((0.0, 0.04), seeds, "OC")
    }
    target.mkdir()
    (target / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (target / "report.md").write_text(write_report(result, policies, seeds), encoding="utf-8")
    with (target / "policies.csv").open("w", newline="", encoding="utf-8") as file:
        rows = [{"error_m": c[0], "speeds": c[1], "seed": s, **p} for (c, s), p in policies.items()]
        writer = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    write_provenance(target, [verdict, *(f / "stage_a" / "course.npz" for f in folders.values())])
    print(write_report(result, policies, seeds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
