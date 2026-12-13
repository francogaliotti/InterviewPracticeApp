"""Compare prompt variants using the deterministic and LLM-judge results.

Reads evals/results/deterministic_results.jsonl and evals/results/judge_results.jsonl,
prints a Markdown report and saves it to evals/results/report.md. No LLM calls.

It reports on the latest generation batch and uses the judge results of the
current judge prompt version (the latest successful one per run). Variants are
ranked by their average judge score (1-5) over all scored criteria.

Run from the project root:

    uv run python -m evals.compare_variants
"""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from evals.deterministic_checks import CHECKS, RESULTS_PATH
from evals.generate_runs import DATASET_PATH, load_cases
from evals.judges.prompts import CHECKED_CRITERIA, JUDGE_PROMPT_VERSION, SCORED_CRITERIA
from evals.judges.run_judge import JUDGE_RESULTS_PATH
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT

REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "report.md"
MIN_CASES_FOR_CONFIDENCE = 20
WORST_RUNS_PER_VARIANT = 3
LOW_SCORE = 3  # scores at or below this are shown in the worst runs

SCORED = list(SCORED_CRITERIA)
PASS_FAIL_CRITERIA = [*CHECKS, *CHECKED_CRITERIA]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def latest_batch(rows: list[dict[str, Any]], batch_id: str | None) -> list[dict[str, Any]]:
    """The rows of ``batch_id`` (a prefix is enough), or of the last batch in the file."""
    if not rows:
        return []
    batch_id = batch_id or rows[-1]["batch_id"]
    return [row for row in rows if str(row.get("batch_id", "")).startswith(batch_id)]


def latest_judgements(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{run_id: evaluations} from each run's latest successful current-version judgement."""
    found = {}
    for row in rows:  # file order: later rows win
        if row.get("judge_prompt_version") == JUDGE_PROMPT_VERSION and row.get("evaluations"):
            found[row["run_id"]] = row["evaluations"]
    return found


def combine(
    deterministic: list[dict[str, Any]], judgements: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """One entry per run: its ids and every criterion's result (checks and judge)."""
    return [
        {
            "run_id": row["run_id"],
            "case_id": row["case_id"],
            "prompt_version": row["prompt_version"],
            "judged": row["run_id"] in judgements,
            "results": {**row["checks"], **judgements.get(row["run_id"], {})},
        }
        for row in deterministic
    ]


# --- statistics ---------------------------------------------------------------------


def scores(runs: list[dict[str, Any]], criteria: Sequence[str]) -> list[int]:
    return [
        run["results"][name]["score"]
        for run in runs
        for name in criteria
        if "score" in run["results"].get(name, {})
    ]


def average(values: list[int]) -> str:
    return f"{mean(values):.2f}" if values else "–"


def pass_rate(runs: list[dict[str, Any]], criteria: Sequence[str]) -> tuple[int, int]:
    """(passed, applicable) over the runs; N/A and missing results are ignored."""
    results = [
        run["results"][name]["result"]
        for run in runs
        for name in criteria
        if run["results"].get(name, {}).get("result") in ("Pass", "Fail")
    ]
    return results.count("Pass"), len(results)


def rate(passed: int, applicable: int) -> str:
    return "–" if applicable == 0 else f"{passed / applicable:.0%} ({passed}/{applicable})"


def problems(run: dict[str, Any]) -> list[str]:
    """The criteria of one run that scored LOW_SCORE or less, or failed, with their reasons."""
    found = []
    for name, item in run["results"].items():
        if item.get("score", 5) <= LOW_SCORE:
            found.append(f"`{name}` scored {item['score']}: {item['reason']}")
        elif item.get("result") == "Fail":
            found.append(f"`{name}` failed: {item['reason']}")
    return found


def worst_runs(runs: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """The ``k`` runs with problems and the lowest average score (then the most problems)."""
    with_problems = [run for run in runs if problems(run)]
    with_problems.sort(key=lambda run: (mean(scores([run], SCORED) or [5]), -len(problems(run))))
    return with_problems[:k]


# --- report -------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def build_report(runs: list[dict[str, Any]], dataset_size: int) -> str:
    present = {run["prompt_version"] for run in runs}
    variants = [v for v in PROMPTS if v in present] + sorted(present - set(PROMPTS))
    by_variant = {v: [run for run in runs if run["prompt_version"] == v] for v in variants}
    not_judged = [run for run in runs if not run["judged"]]

    lines = [
        "# Prompt variant comparison",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Runs: {len(runs)} ({len({r['case_id'] for r in runs})} cases × "
        f"{len(variants)} variants), judge prompt `{JUDGE_PROMPT_VERSION}`",
        "",
    ]
    if dataset_size < MIN_CASES_FOR_CONFIDENCE:
        lines += [
            f"> **Warning:** the dataset has only {dataset_size} cases (fewer than "
            f"{MIN_CASES_FOR_CONFIDENCE}), so small differences between variants may be noise.",
            "",
        ]
    if not_judged:
        lines += [
            f"> **Note:** {len(not_judged)} run(s) have no `{JUDGE_PROMPT_VERSION}` judge "
            "result and only count in the code checks.",
            "",
        ]

    ranked = sorted(
        variants,
        key=lambda v: (
            -mean(scores(by_variant[v], SCORED) or [0]),
            -pass_rate(by_variant[v], PASS_FAIL_CRITERIA)[0],
        ),
    )
    lines += ["## Ranking", "", "By average judge score over all scored criteria (1-5).", ""]
    lines += table(
        ["Variant", "Average score", "Pass/Fail criteria passed"],
        [
            [
                f"**{v}**" if i == 0 else v,
                average(scores(by_variant[v], SCORED)),
                rate(*pass_rate(by_variant[v], PASS_FAIL_CRITERIA)),
            ]
            for i, v in enumerate(ranked)
        ],
    )

    lines += ["", "## Average judge score per criterion (1-5)", ""]
    rows = [[name, *(average(scores(by_variant[v], [name])) for v in variants)] for name in SCORED]
    rows.append(
        [
            "**average**",
            *(f"**{average(scores(by_variant[v], SCORED))}**" for v in variants),
        ]
    )
    lines += table(["Criterion", *variants], rows)

    lines += [
        "",
        "## Pass rate per Pass/Fail criterion",
        "",
        f"Pass / (Pass + Fail); N/A is ignored. The first {len(CHECKS)} are code checks, "
        f"the last {len(CHECKED_CRITERIA)} come from the judge.",
        "",
    ]
    rows = [
        [name, *(rate(*pass_rate(by_variant[v], [name])) for v in variants)]
        for name in PASS_FAIL_CRITERIA
    ]
    lines += table(["Criterion", *variants], rows)

    lines += [
        "",
        f"## {WORST_RUNS_PER_VARIANT} worst runs per variant",
        "",
        f"Runs with a score of {LOW_SCORE} or less or a failed criterion, lowest average "
        "score first.",
    ]
    for variant in variants:
        lines += ["", f"### {variant}", ""]
        worst = worst_runs(by_variant[variant], WORST_RUNS_PER_VARIANT)
        if not worst:
            lines.append(f"No run scored {LOW_SCORE} or less or failed a criterion.")
        for run in worst:
            lines.append(f"- **{run['case_id']}** (run `{run['run_id'][:8]}`)")
            lines += [f"  - {problem}" for problem in problems(run)]

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare_variants",
        description="Compare prompt variants and write evals/results/report.md (no LLM calls).",
    )
    parser.add_argument("--batch", help="Generation batch id or prefix (default: the latest).")
    args = parser.parse_args(argv)

    if not RESULTS_PATH.exists():
        print(
            f"Error: {RESULTS_PATH} not found. Run evals.deterministic_checks first.",
            file=sys.stderr,
        )
        return 2
    deterministic = latest_batch(load_jsonl(RESULTS_PATH), args.batch)
    if not deterministic:
        print("Error: no deterministic results for that batch.", file=sys.stderr)
        return 2
    judge_rows = load_jsonl(JUDGE_RESULTS_PATH) if JUDGE_RESULTS_PATH.exists() else []

    runs = combine(deterministic, latest_judgements(judge_rows))
    report = build_report(runs, len(load_cases(DATASET_PATH)))
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report saved to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
