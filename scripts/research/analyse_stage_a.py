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
H1_MEANS = {
    "supported": ": speeds slow the reaction after training with a wrong reading",
    "refuted": ": no relevant slowing at 40 mm",
    "refuted in its second part": ": the slowing does not depend on the sight",
    "undecided": "",
}
H2_MEANS = {
    "supported": ": no relevant slowing with exact places",
    "refuted": ": speeds slow the reaction with exact places too",
    "undecided": "",
}
CHECK_TITLES = {
    "response_by_analysis_of_variance": "R by analysis of variance",
    "response_far_only": "R without near scenes",
    "followed_mm": "C - N in mm",
    "success_log_odds_C": "Solved C in log-odds",
    "success_log_odds_O": "Solved O in log-odds",
}
SIDES = {-1: "below 0", 0: "includes 0", 1: "above 0"}
ROUNDING = 1e-9
"""A value that lies exactly on a limit must count as such, although it is computed with rounding."""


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


def judge_h1(contrasts_of_response, limit):
    """Status of H1 by the table in Section 3. There is always exactly one."""
    forty, more = contrasts_of_response["at_40"], contrasts_of_response["difference"]
    if forty["high"] < 0 and more["high"] < 0 and max(forty["mean"], more["mean"]) <= -limit + ROUNDING:
        return "supported"
    if forty["low"] > -limit:
        return "refuted"
    if more["low"] > -limit and forty["high"] < 0:
        return "refuted in its second part"
    return "undecided"


def judge_h2(contrasts_of_response, limit):
    """Status of H2: with exact places, speeds do not slow the reaction to a relevant degree."""
    zero = contrasts_of_response["at_0"]
    if zero["high"] < 0 and zero["mean"] <= -limit + ROUNDING:
        return "refuted"
    return "supported" if zero["low"] > -limit else "undecided"


def failed_conditions(validity):
    """The conditions of a valid stage that are not met."""
    return [name.replace("_", " ") for name in REQUIRED if not validity[name]]


def read_results(response_contrasts, corrected, ordinary, limits, validity, check):
    """All rows of the table in Section 3 that apply, as far as Section 6 allows them to be read.

    `corrected` and `ordinary` are the contrasts of success in points, in runs C and O.
    `validity` comes from `judge_validity`, `check` is the verdict of check 2.
    """
    failed = failed_conditions(validity)
    if failed:
        return [f"Stage A is invalid. Not met: {'; '.join(failed)}"]
    small, points = limits["relevant_response"], limits["relevant_points"]
    forty, more = response_contrasts["at_40"], response_contrasts["difference"]
    status = judge_h1(response_contrasts, small)
    found = [f"H1 {status}{H1_MEANS[status]}"]
    if status == "refuted" and more["low"] > -small and forty["high"] < 0:
        found.append("The small slowing at 40 mm does not depend on the sight")
    status_h2 = judge_h2(response_contrasts, small)
    found.append(f"H2 {status_h2}{H2_MEANS[status_h2]}")
    if forty["low"] > 0:
        found.append("Wrong direction: speeds speed the reaction up")
    readable = validity["success_can_be_read"]
    harmed = [
        run for run, part in (("C", corrected), ("O", ordinary))
        if readable and part["at_40"]["high"] < 0 and part["at_40"]["mean"] <= -points + ROUNDING
    ]  # fmt: skip
    if harmed:
        found.append(f"Harm at 40 mm, in run {' and '.join(harmed)}")
        if corrected["difference"]["high"] < 0 and corrected["at_0"]["low"] > -points:
            weak = check["may_be_called_weak_sight"]
            words = "'only when sight is weak' may be said" if weak else "but 40 mm must not be called weak sight"
            found.append(f"H4 supported: {words}")
        else:
            found.append("H4 undecided: that the harm appears only at 40 mm is not shown")
        if status == "refuted":
            found.append("Speeds lower success for another reason")
        elif status != "supported":
            found.append("Speeds lower success. Whether a slower reaction is the reason is undecided")
    elif status == "supported":
        found.append("Speeds slow the reaction. Nothing is said about harm")
    elif readable:
        found.append("Harm undecided: success does not drop by the rule. This is not read as 'no harm'")
    if not readable:
        found.append("Success cannot be read: at 40 mm, both groups lie outside the readable range in run C")
    elif not harmed and not check["harm_can_show"]:
        found.append("Check 2 left no room for harm to show. That no harm was found does not mean that there is none")
    if not check["may_be_called_weak_sight"]:
        found.append("40 mm is called 'less exact sight'. The 'weak' in RQ1 cannot be confirmed")
    return found


def side_of_zero(part):
    """-1 or 1 if the interval lies below or above 0, 0 if it includes 0, None if there is no interval."""
    if not np.isfinite([part["low"], part["high"]]).all():
        return None
    return int(part["low"] > 0) - int(part["high"] < 0)


def find_other_readings(main, success, checks, limits, validity):
    """What the checks of Section 4 say differently from the main test. They never decide.

    Nothing is read if the stage is invalid, and nothing from success if it cannot be read.
    """
    if failed_conditions(validity):
        return []
    small, found = limits["relevant_response"], []
    for name in ("response_by_analysis_of_variance", "response_far_only"):
        part = checks[name]
        if any(side_of_zero(contrast) is None for contrast in part.values()):
            found.append(f"{CHECK_TITLES[name]}: cannot be computed for every policy")
            continue
        for label, judge in (("H1", judge_h1), ("H2", judge_h2)):
            here, there = judge(part, small), judge(main, small)
            if here != there:
                found.append(f"{CHECK_TITLES[name]}: {label} {here}, in the main test {there}")
    pairs = [("followed_mm", checks["followed_mm"], main, "R")]
    if validity["success_can_be_read"]:
        for run, part in checks["success_log_odds"].items():
            pairs.append((f"success_log_odds_{run}", part, success[run], "points"))
    for name, part, usual, unit in pairs:
        for contrast in CONTRASTS:
            here, there = side_of_zero(part[contrast]), side_of_zero(usual[contrast])
            if here is None or there is None:
                found.append(f"{CHECK_TITLES[name]}, {contrast}: cannot be compared for every policy")
            elif here != there:
                title = f"{CHECK_TITLES[name]}, {contrast}"
                found.append(f"{title}: interval {SIDES[here]}, in {unit} {SIDES[there]}")
    return found


def judge_validity(table, limits, reach):
    """Section 6: is the stage valid, and can success be read? `table` holds conditions x seeds."""
    ordinary, corrected = table["solved_O"].mean(1), table["solved_C"].mean(1)
    low, high = limits["readable_solved"]
    return {
        "exact_policies_work": bool(ordinary[:2].max() >= limits["valid_solved"] - ROUNDING),
        "correction_can_be_followed": bool((table["possible"].mean(1) >= reach - ROUNDING).all()),
        "success_can_be_read": bool(((corrected[2:] >= low - ROUNDING) & (corrected[2:] <= high + ROUNDING)).any()),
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
        far &= (course[f"{run}/distance_m"][:, :step] > near_m).all(1)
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
    checks = {
        "response_by_analysis_of_variance": blocked_contrasts(table["response"], level),
        "negative_seeds": {name: sum(v < 0 for v in part["seeds"]) for name, part in main.items()},
        "followed_mm": contrasts(table["followed_mm"], level),
        "response_far_only": contrasts(table["response_far_only"], level),
        "success_log_odds": odds,
    }
    return {
        "validity": validity,
        "reading": read_results(main, success["C"], success["O"], limits, validity, check),
        "other_readings": find_other_readings(main, success, checks, limits, validity),
        "response": main,
        "success_points": success,
        "spread_between_trainings": {
            name: dict(zip(map(str, CONDITIONS), table[name].std(1, ddof=1).tolist()))
            for name in ("response", "solved_O", "solved_C")
        },
        "checks": checks,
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
    """Numbers, solved scenes and commits of one policy. Refuses runs that were not committed."""
    commits = {}
    for part in (folder, folder / "stage_a", folder / "offline"):
        made = json.loads((part / "provenance.json").read_text(encoding="utf-8"))
        if made["uncommitted_changes"]:
            raise SystemExit(f"{part} was made with changes that are not committed")
        if made["study"] != settings:
            raise SystemExit(f"{part} was made with another config")
        commits[{"stage_a": "evaluation", "offline": "offline"}.get(part.name, "training")] = made["git_commit"]
    course, solved = read_course(folder / "stage_a"), read_scenes(folder / "stage_a")
    numbers = measure_policy(course, solved, settings)
    with (folder / "validation.csv").open(newline="", encoding="utf-8") as file:
        last = list(csv.DictReader(file))[-1]
    numbers |= {"validation_loss": float(last["loss"]), "training_loss": float(last["training_loss"])}
    offline = json.loads((folder / "offline" / "offline.json").read_text(encoding="utf-8"))
    numbers |= {f"{step}_{key}": value for step, part in offline.items() for key, value in part.items()}
    return numbers, solved, commits


def group_commits(commits):
    """Which parts of which runs were made at which commit. `commits` is by run name and part."""
    groups = {}
    for run, parts in commits.items():
        for part, commit in parts.items():
            groups.setdefault(commit, {}).setdefault(part, []).append(run)
    return groups


def describe_commits(commits):
    """One line if all runs were made at one commit, else one line for every commit and part."""
    groups = group_commits(commits)
    if len(groups) == 1:
        return [f"All {len(commits)} runs were trained, evaluated and measured offline at commit `{next(iter(groups))}`."]
    lines = ["**The runs were made at different commits:**", ""]
    for commit, parts in groups.items():
        for part, runs in parts.items():
            which = "all runs" if len(runs) == len(commits) else ", ".join(runs)
            lines.append(f"- `{commit}`, {part}: {which}")
    return lines


def describe_checks(result):
    """The checks of Section 4 as a table. Numbers only; what they say differently stands next to the main result."""
    checks = result["checks"]
    parts = {name: checks[name] for name in CHECK_TITLES if name in checks}
    parts |= {f"success_log_odds_{run}": part for run, part in checks["success_log_odds"].items()}
    lines = ["| Check | Contrast | Mean | Interval |", "|" + "---|" * 4]
    for name, part in parts.items():
        for contrast, c in part.items():
            cells = (CHECK_TITLES[name], contrast, f"{c['mean']:.3g}", f"{c['low']:.3g} to {c['high']:.3g}")
            lines.append(f"| {' | '.join(cells)} |")
    count = len(result["response"]["at_0"]["seeds"])
    signs = ", ".join(f"{name} in {n} of {count}" for name, n in checks["negative_seeds"].items())
    return [*lines, "", f"Seeds in which the contrast of R is below 0: {signs}."]


def markdown_table(titles, rows):
    return [f"| {' | '.join(map(str, cells))} |" for cells in (titles, ["---"] * len(titles), *rows)]


def describe_conditions(result, policies, seeds, settings):
    """What decides about validity, the spread between trainings, and the start of the move, by condition."""
    numbers = {
        "R": "response", "Solved O": "solved_O", "Solved C": "solved_C", "(O - N) / correction": "possible",
        "Fastest joint at the correction (rad/s)": "speed_at_change_rad_s",
        "Way done at the correction (mm)": "moved_at_change_mm",
    }  # fmt: skip
    first, last = settings["correction"]["course_steps"]
    steps = {f"R at step {s}": f"response_step_{s}" for s in range(first, last + 1)}
    spread = result["spread_between_trainings"]
    rows = []
    for title, name in (numbers | steps).items():
        means = [np.mean([policies[c, s][name] for s in seeds]) for c in CONDITIONS]
        rows.append([title, *(f"{m:.3g}" for m in means)])
        if name in spread:
            rows.append([f"{title}, spread", *(f"{spread[name][str(c)]:.3g}" for c in CONDITIONS)])
    titles = [f"{round(e * 1000)} mm, {'with' if speeds else 'without'} speeds" for e, speeds in CONDITIONS]
    return markdown_table(["Mean of the seeds", *titles], rows)


def describe_offline(policies, seeds):
    """The offline measures of every policy, as far as its condition has them."""
    names = list(dict.fromkeys(n for p in policies.values() for n in p if n.startswith("step_")))
    names = ["training_loss", "validation_loss", *names]
    rows = []
    for (error, speeds), seed in product(CONDITIONS, seeds):
        values = [policies[(error, speeds), seed].get(name) for name in names]
        cells = ["" if v is None else f"{v:.3g}" for v in values]
        rows.append([round(error * 1000), "yes" if speeds else "no", seed, *cells])
    return markdown_table(["Error (mm)", "Speeds", "Seed", *(n.replace("_", " ") for n in names)], rows)


def write_report(result, policies, settings):
    """The results in words and tables: first every policy, then every seed, then the means."""
    seeds, check = settings["conditions"]["seeds"], result["check_2"]
    lines = ["# Stage A", "", *[f"- {line}" for line in result["reading"]], ""]
    if not failed_conditions(result["validity"]):
        others = result["other_readings"]
        if others:
            lines += ["**Checks that point to another reading.** The main test decides.", ""]
            lines += [*[f"- {line}" for line in others], ""]
        else:
            lines += ["No check points to another reading.", ""]
        if not result["validity"]["success_can_be_read"]:
            lines += ["The checks of success are not compared, because success cannot be read.", ""]
    lines += ["Validity:", ""]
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
    lines += ["", "Checks of the main test and of success:", "", *describe_checks(result)]
    lines += ["", "By condition:", "", *describe_conditions(result, policies, seeds, settings)]
    loss, room = check["loss_points"], check["room_for_harm_points"]
    lines += ["", f"Check 2: 40 mm cost {loss:.1f} points; the correction was worth {room:.1f} points at 40 mm."]
    lines += ["", "Offline measures (descriptive):", "", *describe_offline(policies, seeds)]
    lines += ["", "Rank correlations within one size of the error, ten policies each (a hint at most):", ""]
    ranks = [[name, "-" if value is None else f"{value:.2f}"] for name, value in result["rank_correlations"].items()]
    lines += markdown_table(["Pair", "Spearman"], ranks)
    lines += ["", "Pairs of policies on the same scenes, without against with speeds. This covers the choice of"]
    lines += ["scenes only and says nothing about the method:", ""]
    pairs = [[n, p["only_first"], p["only_second"], f"{p['p']:.3g}"] for n, p in result["scene_by_scene"].items()]
    lines += markdown_table(["Pair", "Only without", "Only with", "McNemar p"], pairs)
    lines += ["", *describe_commits(result["commits"])]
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
    allowed = ("joint_error_zero_is_possible", "wrong_level_works", "exact_level_can_be_measured")
    stopped = [name.replace("_", " ") for name in allowed if not check[name]]
    if stopped:
        raise SystemExit(f"check 2 stopped stage A. Not met: {'; '.join(stopped)}")
    missing = [f.name for f in folders.values() if not (f / "offline" / "offline.json").exists()]
    if missing:
        raise SystemExit(f"not complete: {', '.join(missing)}")
    read = {key: read_policy(folder, settings) for key, folder in folders.items()}
    policies = {key: numbers for key, (numbers, _, _) in read.items()}
    result = analyse(policies, settings, check)
    result["commits"] = {folders[key].name: commits for key, (_, _, commits) in read.items()}
    result["check_2"] = check
    result["rank_correlations"] = rank_correlations(policies, seeds)
    result["scene_by_scene"] = {
        f"{round(error * 1000)} mm, seed {seed}, run {run}": compare_scenes(
            read[(error, False), seed][1][run], read[(error, True), seed][1][run]
        )
        for error, seed, run in product((0.0, 0.04), seeds, "OC")
    }
    target.mkdir()
    (target / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (target / "report.md").write_text(write_report(result, policies, settings), encoding="utf-8")
    with (target / "policies.csv").open("w", newline="", encoding="utf-8") as file:
        rows = [{"error_m": c[0], "speeds": c[1], "seed": s, **p} for (c, s), p in policies.items()]
        writer = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    write_provenance(target, [verdict, *(f / "stage_a" / "course.npz" for f in folders.values())])
    print(write_report(result, policies, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
