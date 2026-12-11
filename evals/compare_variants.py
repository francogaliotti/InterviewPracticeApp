"""Compare prompt variants using the deterministic and LLM-judge results.

Reads evals/results/deterministic_results.jsonl and evals/results/judge_results.jsonl,
prints a Markdown report and saves it to evals/results/report.md. No LLM calls.

By default it reports on the latest generation batch in the deterministic results
and uses only judge results from the current judge prompt version. If a run was
judged more than once, its latest successful judgement is used.

Run from the project root:

    uv run python -m evals.compare_variants
"""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.deterministic_checks import CHECKS, FAIL, NA, PASS, RESULTS_PATH
from evals.generate_runs import DATASET_PATH, load_cases
from evals.judges.prompts import JUDGE_PROMPT_VERSION, judge_criteria
from evals.judges.run_judge import JUDGE_RESULTS_PATH
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT

REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "report.md"
MIN_CASES_FOR_CONFIDENCE = 20
WORST_RUNS_PER_VARIANT = 3

DETERMINISTIC = "check"
JUDGE = "judge"


def all_criteria(judge_prompt_version: str) -> list[tuple[str, str]]:
    """(criterion, source) rows: the code checks, then the judge version's criteria."""
    return [(name, DETERMINISTIC) for name in CHECKS] + [
        (name, JUDGE) for name in judge_criteria(judge_prompt_version)
    ]


# --- loading and combining ---------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_deterministic(rows: list[dict[str, Any]], batch_id: str | None) -> list[dict[str, Any]]:
    """Keep the rows of ``batch_id`` (a prefix is enough), or of the latest batch if None."""
    if not rows:
        return []
    if batch_id is None:
        batch_id = rows[-1]["batch_id"]
    return [row for row in rows if str(row.get("batch_id", "")).startswith(str(batch_id))]


def select_judgements(
    rows: list[dict[str, Any]], run_ids: set[str], judge_prompt_version: str
) -> dict[str, dict[str, Any]]:
    """Return {run_id: judge row} with the latest successful judgement of each run."""
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:  # file order: later rows win
        if (
            row.get("run_id") in run_ids
            and row.get("judge_prompt_version") == judge_prompt_version
            and row.get("status") == "success"
            and row.get("evaluations")
        ):
            selected[row["run_id"]] = row
    return selected


def combine(
    deterministic: list[dict[str, Any]], judgements: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """One entry per run with every criterion's result, reason and source."""
    runs = []
    for row in deterministic:
        results = {
            name: {**row["checks"][name], "source": DETERMINISTIC}
            for name in CHECKS
            if name in row["checks"]
        }
        judged = judgements.get(row["run_id"])
        if judged is not None:
            for name in judged["evaluations"]:
                if name not in CHECKS:
                    results[name] = {**judged["evaluations"][name], "source": JUDGE}
        runs.append(
            {
                "run_id": row["run_id"],
                "batch_id": row["batch_id"],
                "case_id": row["case_id"],
                "prompt_version": row["prompt_version"],
                "model": row.get("model"),
                "judge_model": judged["judge_model"] if judged else None,
                "judged": judged is not None,
                "results": results,
            }
        )
    return runs


# --- statistics ---------------------------------------------------------------------


def ordered_variants(runs: list[dict[str, Any]]) -> list[str]:
    present = {run["prompt_version"] for run in runs}
    return [v for v in PROMPTS if v in present] + sorted(present - set(PROMPTS))


def count(
    runs: list[dict[str, Any]], criteria: Sequence[str] | None = None, source: str | None = None
) -> tuple[int, int]:
    """(passed, applicable) over the runs, ignoring N/A and criteria that were not judged."""
    passed = applicable = 0
    for run in runs:
        for name, item in run["results"].items():
            if criteria is not None and name not in criteria:
                continue
            if source is not None and item["source"] != source:
                continue
            if item["result"] == NA:
                continue
            applicable += 1
            passed += item["result"] == PASS
    return passed, applicable


def rate(passed: int, applicable: int) -> str:
    return "–" if applicable == 0 else f"{passed / applicable:.0%} ({passed}/{applicable})"


def run_score(run: dict[str, Any]) -> tuple[int, float]:
    """(number of Fails, pass rate) for ranking runs from worst to best."""
    passed, applicable = count([run])
    fails = applicable - passed
    return fails, (passed / applicable if applicable else 1.0)


def worst_runs(runs: list[dict[str, Any]], variant: str, k: int) -> list[dict[str, Any]]:
    """The ``k`` runs of ``variant`` with the most Fails (ties: lower pass rate, then case id)."""
    failing = [r for r in runs if r["prompt_version"] == variant and run_score(r)[0] > 0]
    failing.sort(key=lambda r: (-run_score(r)[0], run_score(r)[1], r["case_id"]))
    return failing[:k]


# --- report -------------------------------------------------------------------------


def _table(header: list[str], rows: list[list[str]], align_right_from: int = 1) -> list[str]:
    separator = ["---" if i < align_right_from else "---:" for i in range(len(header))]
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def build_report(runs: list[dict[str, Any]], dataset_size: int, judge_prompt_version: str) -> str:
    variants = ordered_variants(runs)
    by_variant = {v: [r for r in runs if r["prompt_version"] == v] for v in variants}
    cases = sorted({r["case_id"] for r in runs})
    generators = sorted({str(r["model"]) for r in runs})
    judges = sorted({str(r["judge_model"]) for r in runs if r["judge_model"]})
    not_judged = [r for r in runs if not r["judged"]]

    lines = [
        "# Prompt variant comparison",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Generation batch: `{runs[0]['batch_id']}`",
        f"- Runs: {len(runs)} ({len(cases)} cases × {len(variants)} variants)",
        f"- Generator model: {', '.join(generators)}",
        f"- Judge model: {', '.join(judges) or 'none'} · judge prompt `{judge_prompt_version}`",
        "",
    ]

    if dataset_size < MIN_CASES_FOR_CONFIDENCE:
        lines += [
            f"> **Warning:** the dataset has only {dataset_size} cases (fewer than "
            f"{MIN_CASES_FOR_CONFIDENCE}). One run changes a variant's rate on a criterion "
            f"by at least {1 / max(len(cases), 1):.0%} (more for criteria that apply to fewer "
            "cases), so small differences between variants may be noise.",
            "",
        ]
    if not_judged:
        missing = ", ".join(f"{r['case_id']} × {r['prompt_version']}" for r in not_judged)
        lines += [
            f"> **Note:** {len(not_judged)} run(s) have no `{judge_prompt_version}` judge "
            f"result, so their judge criteria are not counted: {missing}.",
            "",
        ]

    # Pass rate per criterion and variant.
    lines += [
        "## Pass rate per criterion",
        "",
        "Pass / (Pass + Fail); N/A results are ignored. "
        "`check` = deterministic code check, `judge` = LLM judge.",
        "",
    ]
    rows = []
    for name, source in all_criteria(judge_prompt_version):
        cells = [rate(*count(by_variant[v], [name])) for v in variants]
        rows.append([name, source, *cells])
    rows.append(["**all criteria**", "", *(f"**{rate(*count(by_variant[v]))}**" for v in variants)])
    lines += _table(["Criterion", "Type", *variants], rows, align_right_from=2)
    lines.append("")

    # Overall pass rate per variant, best first.
    lines += ["## Overall Pass rate per variant", ""]
    overall_rows = []
    ranked = sorted(variants, key=lambda v: -_ratio(*count(by_variant[v])))
    for variant in ranked:
        variant_runs = by_variant[variant]
        passed, applicable = count(variant_runs)
        failing_runs = sum(1 for r in variant_runs if run_score(r)[0] > 0)
        overall_rows.append(
            [
                variant,
                rate(passed, applicable),
                rate(*count(variant_runs, source=DETERMINISTIC)),
                rate(*count(variant_runs, source=JUDGE)),
                str(applicable - passed),
                f"{failing_runs}/{len(variant_runs)}",
            ]
        )
    lines += _table(
        ["Variant", "Overall", "Checks", "Judge", "Fails", "Runs with a Fail"], overall_rows
    )
    lines.append("")

    # Worst runs per variant.
    lines += [f"## {WORST_RUNS_PER_VARIANT} worst runs per variant", ""]
    lines.append("Ranked by number of failed criteria, then by pass rate.")
    lines.append("")
    for variant in variants:
        lines += [f"### {variant}", ""]
        worst = worst_runs(runs, variant, WORST_RUNS_PER_VARIANT)
        if not worst:
            lines += ["No run failed any criterion.", ""]
            continue
        for run in worst:
            fails, ratio = run_score(run)
            lines.append(
                f"- **{run['case_id']}**: {fails} failed, {ratio:.0%} passed "
                f"(run `{run['run_id'][:8]}`)"
            )
            for name, item in run["results"].items():
                if item["result"] == FAIL:
                    lines.append(f"  - `{name}` ({item['source']}): {item['reason']}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _ratio(passed: int, applicable: int) -> float:
    return passed / applicable if applicable else 0.0


# --- command line -------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare_variants",
        description="Compare prompt variants and write evals/results/report.md (no LLM calls).",
    )
    parser.add_argument(
        "--deterministic",
        type=Path,
        default=RESULTS_PATH,
        help="Deterministic results (default: evals/results/deterministic_results.jsonl).",
    )
    parser.add_argument(
        "--judge",
        type=Path,
        default=JUDGE_RESULTS_PATH,
        help="Judge results (default: evals/results/judge_results.jsonl).",
    )
    parser.add_argument("--batch", help="Generation batch id or prefix (default: the latest).")
    parser.add_argument(
        "--judge-prompt-version",
        default=JUDGE_PROMPT_VERSION,
        help=f"Judge prompt version to use (default: {JUDGE_PROMPT_VERSION}).",
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Dataset file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_PATH,
        help="Where to save the report (default: evals/results/report.md).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.deterministic.exists():
        print(
            f"Error: {args.deterministic} not found. Run evals.deterministic_checks first.",
            file=sys.stderr,
        )
        return 2

    deterministic = select_deterministic(load_jsonl(args.deterministic), args.batch)
    if not deterministic:
        print("Error: no deterministic results for that batch.", file=sys.stderr)
        return 2

    judge_rows = load_jsonl(args.judge) if args.judge.exists() else []
    run_ids = {row["run_id"] for row in deterministic}
    judgements = select_judgements(judge_rows, run_ids, args.judge_prompt_version)

    runs = combine(deterministic, judgements)
    report = build_report(runs, len(load_cases(args.dataset)), args.judge_prompt_version)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
