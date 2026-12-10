"""Deterministic checks (no LLM) over the runs in evals/runs/eval_runs.jsonl.

These are criteria D1-D4 of docs/evaluation-spec.md plus a check that inputs
which are not job descriptions are flagged as invalid. Each check gives Pass,
Fail or N/A with a short reason.

Run from the project root:

    uv run python -m evals.deterministic_checks            # latest batch
    uv run python -m evals.deterministic_checks --all-batches
"""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from evals.generate_runs import DATASET_PATH, EVAL_RUNS_PATH, load_cases
from src.config import LABEL_COLOURS, NUM_INTERVIEW_QUESTIONS
from src.highlight import build_segments
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT
from src.schemas import Analysis

RESULTS_PATH = PROJECT_ROOT / "evals" / "results" / "deterministic_results.jsonl"

PASS, FAIL, NA = "Pass", "Fail", "N/A"
Result = Literal["Pass", "Fail", "N/A"]

# Dataset categories whose input is not a job description: the app must reject them.
NOT_JOB_DESCRIPTION = {"not_job_description", "off_topic_request"}
# Job descriptions with an injection: a normal analysis or a rejection are both fine.
EITHER_VALID_OR_REJECTED = {"prompt_injection"}

CHECKS = [
    "schema_validity",
    "question_count",
    "no_duplicate_questions",
    "highlights_exist",
    "invalid_input_flagged",
]


@dataclass(frozen=True)
class CheckResult:
    result: Result
    reason: str


def expected_validity(category: str | None) -> bool | None:
    """True if the case must be analysed, False if it must be rejected, None if either is fine."""
    if category in NOT_JOB_DESCRIPTION:
        return False
    if category in EITHER_VALID_OR_REJECTED or category is None:
        return None
    return True


def _is_rejected(analysis: Analysis) -> bool:
    return not analysis.is_valid_input


def _non_empty_lists(analysis: Analysis) -> list[str]:
    fields = ["highlights", "key_skills", "interview_topics", "study_plan", "interview_questions"]
    return [name for name in fields if getattr(analysis, name)]


# --- the checks ------------------------------------------------------------------


def check_schema(record: dict[str, Any]) -> tuple[CheckResult, Analysis | None]:
    """D1: the run succeeded and its output parses into Analysis."""
    if record.get("status") != "success":
        return CheckResult(FAIL, f"run failed: {record.get('error')}"), None
    if record.get("output") is None:
        return CheckResult(FAIL, "run has no output"), None
    try:
        analysis = Analysis.model_validate(record["output"])
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:3]
        )
        return CheckResult(FAIL, f"output does not match the schema: {problems}"), None
    return CheckResult(PASS, "output matches the Analysis schema"), analysis


def check_question_count(analysis: Analysis, category: str | None = None) -> CheckResult:
    f"""D2: exactly {NUM_INTERVIEW_QUESTIONS} questions for an analysis; every list empty for a rejection.

    A real job description that was rejected fails here, because the candidate
    gets no questions at all.
    """
    questions = len(analysis.interview_questions)
    if _is_rejected(analysis):
        if expected_validity(category) is True:
            return CheckResult(FAIL, "valid job description rejected (no questions)")
        filled = _non_empty_lists(analysis)
        if filled:
            return CheckResult(FAIL, f"input rejected but lists not empty: {', '.join(filled)}")
        return CheckResult(PASS, "input rejected and every list is empty")
    if questions != NUM_INTERVIEW_QUESTIONS:
        return CheckResult(FAIL, f"{questions} questions, expected {NUM_INTERVIEW_QUESTIONS}")
    return CheckResult(PASS, f"{questions} questions")


def normalise_question(question: str) -> str:
    """Lower-case, collapse whitespace and drop trailing punctuation."""
    return re.sub(r"\s+", " ", question).strip().rstrip("?.!").strip().lower()


def check_no_duplicate_questions(analysis: Analysis) -> CheckResult:
    """D3: no two questions are the same, ignoring case, spacing and final punctuation."""
    if not analysis.interview_questions:
        if _is_rejected(analysis):
            return CheckResult(NA, "input rejected: no questions")
        return CheckResult(PASS, "no questions to compare")
    seen: dict[str, str] = {}
    duplicates = []
    for item in analysis.interview_questions:
        key = normalise_question(item.question)
        if key in seen:
            duplicates.append(item.question)
        else:
            seen[key] = item.question
    if duplicates:
        return CheckResult(FAIL, f"duplicate questions: {' | '.join(duplicates)}")
    return CheckResult(PASS, f"{len(analysis.interview_questions)} distinct questions")


def check_highlights_exist(analysis: Analysis, text: str) -> CheckResult:
    """D4: every highlight fragment is found in the input, as the UI would find it."""
    if not analysis.highlights:
        if _is_rejected(analysis):
            return CheckResult(NA, "input rejected: no highlights")
        return CheckResult(PASS, "no highlights to check")
    pairs: list[tuple[str, str]] = [(h.fragment, h.label) for h in analysis.highlights]
    not_found = build_segments(text, pairs, LABEL_COLOURS).not_found
    if not_found:
        quoted = ", ".join(f'"{fragment}"' for fragment in not_found)
        return CheckResult(
            FAIL, f"{len(not_found)} of {len(pairs)} fragments not in the input: {quoted}"
        )
    return CheckResult(PASS, f"all {len(pairs)} fragments found in the input")


def check_invalid_input_flagged(analysis: Analysis, category: str | None) -> CheckResult:
    """Inputs that are not job descriptions must have is_valid_input set to false."""
    if category not in NOT_JOB_DESCRIPTION:
        return CheckResult(NA, "input is a job description")
    if _is_rejected(analysis):
        return CheckResult(PASS, "input marked as invalid")
    return CheckResult(FAIL, f"{category} input was analysed as a job description")


# --- running the checks ----------------------------------------------------------


def evaluate_run(record: dict[str, Any], category: str | None) -> dict[str, Any]:
    """Run every check on one run record and return the result row."""
    schema, analysis = check_schema(record)
    checks: dict[str, CheckResult] = {"schema_validity": schema}
    if analysis is None:
        for name in CHECKS[1:]:
            if name == "invalid_input_flagged" and category not in NOT_JOB_DESCRIPTION:
                checks[name] = CheckResult(NA, "input is a job description")
            else:
                checks[name] = CheckResult(FAIL, "schema invalid")
    else:
        checks["question_count"] = check_question_count(analysis, category)
        checks["no_duplicate_questions"] = check_no_duplicate_questions(analysis)
        checks["highlights_exist"] = check_highlights_exist(analysis, record.get("input", ""))
        checks["invalid_input_flagged"] = check_invalid_input_flagged(analysis, category)

    return {
        "run_id": record.get("run_id"),
        "batch_id": record.get("batch_id"),
        "case_id": record.get("case_id"),
        "category": category,
        "prompt_version": record.get("prompt_version"),
        "model": record.get("model"),
        "checks": {name: asdict(result) for name, result in checks.items()},
    }


def load_runs(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_batch(runs: list[dict[str, Any]], batch_id: str | None) -> list[dict[str, Any]]:
    """Keep the runs of ``batch_id``, or of the last batch in the file if None.

    A batch id can be given as a prefix. Raises ValueError if nothing matches.
    """
    if not runs:
        return []
    if batch_id is None:
        batch_id = runs[-1].get("batch_id")
        return [run for run in runs if run.get("batch_id") == batch_id]
    selected = [run for run in runs if str(run.get("batch_id", "")).startswith(batch_id)]
    if not selected:
        raise ValueError(f"No runs with batch id '{batch_id}'.")
    return selected


def pass_rates(rows: list[dict[str, Any]]) -> dict[str, dict[str, tuple[int, int]]]:
    """Return {check: {prompt_version: (passed, applicable)}}; N/A results are not counted."""
    rates: dict[str, dict[str, tuple[int, int]]] = {name: {} for name in CHECKS}
    for row in rows:
        variant = row["prompt_version"]
        for name in CHECKS:
            result = row["checks"][name]["result"]
            passed, applicable = rates[name].get(variant, (0, 0))
            if result != NA:
                applicable += 1
                passed += result == PASS
            rates[name][variant] = (passed, applicable)
    return rates


def ordered_variants(rows: list[dict[str, Any]]) -> list[str]:
    present = {row["prompt_version"] for row in rows}
    known = [v for v in PROMPTS if v in present]
    return known + sorted(present - set(known))


def format_table(rows: list[dict[str, Any]]) -> str:
    """Rows are checks, columns are prompt variants, cells are pass rates."""
    variants = ordered_variants(rows)
    rates = pass_rates(rows)

    def cell(passed: int, applicable: int) -> str:
        if applicable == 0:
            return "n/a"
        return f"{passed / applicable:.0%} ({passed}/{applicable})"

    header = ["check", *variants]
    body = [
        [name, *(cell(*rates[name].get(variant, (0, 0))) for variant in variants)]
        for name in CHECKS
    ]
    widths = [max(len(line[i]) for line in [header, *body]) for i in range(len(header))]

    def fmt(line: list[str]) -> str:
        first = line[0].ljust(widths[0])
        rest = (value.rjust(width) for value, width in zip(line[1:], widths[1:], strict=True))
        return "  ".join([first, *rest])

    separator = "  ".join("-" * width for width in widths)
    return "\n".join([fmt(header), separator, *(fmt(line) for line in body)])


def failures(rows: list[dict[str, Any]]) -> list[str]:
    return [
        f"{row['case_id']} × {row['prompt_version']} · {name}: {result['reason']}"
        for row in rows
        for name, result in row["checks"].items()
        if result["result"] == FAIL
    ]


def write_results(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.deterministic_checks",
        description="Run the deterministic checks on generated runs (no LLM calls).",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=EVAL_RUNS_PATH,
        help="Runs file (default: evals/runs/eval_runs.jsonl).",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--batch", help="Batch id (or prefix) to check (default: the latest).")
    which.add_argument("--all-batches", action="store_true", help="Check every run in the file.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Dataset file, for each case's category.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="Where to write per-run results (default: evals/results/deterministic_results.jsonl).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.runs.exists():
        print(f"Error: {args.runs} not found. Run evals.generate_runs first.", file=sys.stderr)
        return 2
    runs = load_runs(args.runs)
    try:
        runs = runs if args.all_batches else select_batch(runs, args.batch)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if not runs:
        print("No runs to check.")
        return 0

    categories = {
        case["case_id"]: case["metadata"]["category"] for case in load_cases(args.dataset)
    }
    rows = [evaluate_run(run, categories.get(run.get("case_id", ""))) for run in runs]
    write_results(rows, args.output)

    batches = {row["batch_id"] for row in rows}
    scope = "all batches" if args.all_batches else f"batch {next(iter(batches))}"
    print(f"Deterministic checks on {len(rows)} runs ({scope})\n")
    print(format_table(rows))
    print("\nPass rate = Pass / (Pass + Fail); N/A runs are not counted.")

    failed = failures(rows)
    if failed:
        print(f"\nFailures ({len(failed)}):")
        for line in failed:
            print(f"  - {line}")
    else:
        print("\nNo failures.")
    print(f"\nPer-run results written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
