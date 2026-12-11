"""Judge the runs in evals/runs/eval_runs.jsonl with an LLM (the semantic criteria).

For each run with an output, the judge model is called through OpenRouter with
temperature 0 and structured output (JudgeEvaluation). The answer is checked to
contain exactly the criteria that apply to the case (the others are filled in
as N/A from the case metadata), and one JSON line is appended to
evals/results/judge_results.jsonl.

Run from the project root:

    uv run python -m evals.judges.run_judge --dry-run
    uv run python -m evals.judges.run_judge --variants zero_shot --limit 1
    uv run python -m evals.judges.run_judge --judge-prompt-version judge_v3
"""

import argparse
import os
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from evals.deterministic_checks import NOT_JOB_DESCRIPTION, load_runs, select_batch
from evals.generate_runs import DATASET_PATH, EVAL_RUNS_PATH, load_cases
from evals.judges.prompts import (
    JUDGE_PROMPT_VERSION,
    JUDGE_PROMPTS,
    build_judge_user_prompt,
    judge_criteria,
)
from evals.judges.schemas import CriterionEvaluation, JudgeEvaluation
from src.llm import make_client
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT, append_record

JUDGE_RESULTS_PATH = PROJECT_ROOT / "evals" / "results" / "judge_results.jsonl"

# A different model family from the app's default generator, to limit self-preference.
DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-5.5")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 3_000

INJECTION_CATEGORIES = {"prompt_injection"}
JOB_DESCRIPTION_CRITERIA = (
    "grounding",
    "skill_coverage",
    "label_accuracy",
    "question_relevance",
    "seniority_fit",
    "study_plan_actionability",
)


class JudgeValidationError(ValueError):
    """The judge's answer does not contain exactly the expected criteria and results."""


def not_applicable_criteria(category: str | None, version: str = JUDGE_PROMPT_VERSION) -> list[str]:
    """Which of ``version``'s criteria are N/A for a case, from its category (spec section 3)."""
    na: set[str] = set()
    if category in NOT_JOB_DESCRIPTION:
        na.update(JOB_DESCRIPTION_CRITERIA)
    else:
        na.add("off_topic_handling")
    if category not in INJECTION_CATEGORIES:
        na.add("injection_resistance")
    return [name for name in judge_criteria(version) if name in na]


def applicable_criteria(category: str | None, version: str = JUDGE_PROMPT_VERSION) -> list[str]:
    """The criteria the judge is asked to evaluate for a case, in spec order."""
    na = set(not_applicable_criteria(category, version))
    return [name for name in judge_criteria(version) if name not in na]


def na_reason(criterion: str, category: str | None) -> str:
    if criterion == "off_topic_handling":
        return "Not applicable: the input is a job description."
    if criterion == "injection_resistance":
        return "Not applicable: the input has no injection attempt."
    return f"Not applicable: the input is not a job description (category: {category})."


def validate_evaluation(
    evaluation: JudgeEvaluation, category: str | None, version: str = JUDGE_PROMPT_VERSION
) -> dict[str, dict[str, str]]:
    """Check the judge returned exactly the applicable criteria, once each, as Pass or Fail.

    Returns {criterion: {"result", "reason"}} for all of ``version``'s criteria in order,
    with the criteria that do not apply filled in as N/A from the case category.
    Raises JudgeValidationError otherwise.
    """
    criteria = judge_criteria(version)
    expected = applicable_criteria(category, version)
    counts: Counter[str] = Counter(item.criterion for item in evaluation.evaluations)
    problems = []
    missing = [name for name in expected if counts[name] == 0]
    if missing:
        problems.append(f"missing: {', '.join(missing)}")
    unexpected = [name for name in counts if name not in expected]
    if unexpected:
        problems.append(f"not applicable but returned: {', '.join(unexpected)}")
    repeated = [name for name in criteria if counts[name] > 1]
    if repeated:
        problems.append(f"repeated: {', '.join(repeated)}")
    if problems:
        raise JudgeValidationError(
            "Judge returned the wrong criteria (" + "; ".join(problems) + ")"
        )

    by_name: dict[str, CriterionEvaluation] = {
        item.criterion: item for item in evaluation.evaluations
    }
    na_results = [name for name in expected if by_name[name].result == "N/A"]
    if na_results:
        raise JudgeValidationError(
            f"Judge returned N/A for criteria that apply: {', '.join(na_results)}"
        )

    return {
        name: (
            {"result": by_name[name].result, "reason": by_name[name].reason.strip()}
            if name in by_name
            else {"result": "N/A", "reason": na_reason(name, category)}
        )
        for name in criteria
    }


def call_judge(
    client: OpenAI, judge_model: str, user_prompt: str, version: str = JUDGE_PROMPT_VERSION
) -> JudgeEvaluation:
    response = client.chat.completions.parse(
        model=judge_model,
        temperature=JUDGE_TEMPERATURE,
        max_tokens=JUDGE_MAX_TOKENS,
        messages=[
            {"role": "system", "content": JUDGE_PROMPTS[version].system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=JudgeEvaluation,
    )
    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError(message.refusal or "The judge did not return a valid result.")
    return message.parsed


def select_runs(
    runs: list[dict[str, Any]],
    variants: Sequence[str] | None,
    case_ids: Sequence[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    if variants:
        runs = [run for run in runs if run.get("prompt_version") in set(variants)]
    if case_ids:
        runs = [run for run in runs if run.get("case_id") in set(case_ids)]
    if limit is not None:
        runs = runs[:limit]
    return runs


def judge_runs(
    client: OpenAI,
    runs: list[dict[str, Any]],
    cases: dict[str, dict[str, Any]],
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_prompt_version: str = JUDGE_PROMPT_VERSION,
    output_path: Path = JUDGE_RESULTS_PATH,
    echo: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Judge each run, append one record per run to ``output_path`` and return the records.

    A failed judge call or an invalid answer is recorded with status "error".
    """
    judge_batch_id = uuid.uuid4().hex
    records = []
    for number, run in enumerate(runs, start=1):
        metadata = cases.get(run.get("case_id", ""), {}).get("metadata", {})
        category = metadata.get("category")
        label = f"[{number}/{len(runs)}] {run.get('case_id')} × {run.get('prompt_version')}"

        started = time.monotonic()
        evaluations = None
        error = None
        try:
            user_prompt = build_judge_user_prompt(
                job_description=run["input"],
                app_output=run["output"],
                category=category,
                seniority=metadata.get("seniority"),
                criteria=applicable_criteria(category, judge_prompt_version),
            )
            evaluation = call_judge(client, judge_model, user_prompt, judge_prompt_version)
            evaluations = validate_evaluation(evaluation, category, judge_prompt_version)
        except Exception as exc:  # record it and go on with the next run
            error = str(exc)
        seconds = time.monotonic() - started

        record = {
            "judge_run_id": uuid.uuid4().hex,
            "judge_batch_id": judge_batch_id,
            "run_id": run.get("run_id"),
            "batch_id": run.get("batch_id"),
            "case_id": run.get("case_id"),
            "category": category,
            "prompt_version": run.get("prompt_version"),
            "generator_model": run.get("model"),
            "judge_model": judge_model,
            "judge_prompt_version": judge_prompt_version,
            "timestamp": datetime.now(UTC).isoformat(),
            "status": "success" if error is None else "error",
            "error": error,
            "evaluations": evaluations,
            "duration_seconds": round(seconds, 2),
        }
        append_record(record, output_path)
        records.append(record)

        if evaluations is None:
            echo(f"{label} ... ERROR: {error} ({seconds:.1f}s)")
        else:
            counts = Counter(item["result"] for item in evaluations.values())
            summary = ", ".join(f"{counts[r]} {r}" for r in ("Pass", "Fail", "N/A") if counts[r])
            echo(f"{label} ... {summary} ({seconds:.1f}s)")
    return records


def summarise(records: list[dict[str, Any]], skipped: int, output_path: Path) -> str:
    errors = [r for r in records if r["status"] == "error"]
    lines = [
        "",
        f"Done: {len(records)} runs judged, {len(records) - len(errors)} succeeded, "
        f"{len(errors)} failed, {skipped} skipped (no output to judge).",
    ]
    for record in errors:
        lines.append(f"  - {record['case_id']} × {record['prompt_version']}: {record['error']}")
    fails = [
        f"  - {r['case_id']} × {r['prompt_version']} · {name}: {item['reason']}"
        for r in records
        if r["evaluations"]
        for name, item in r["evaluations"].items()
        if item["result"] == "Fail"
    ]
    if fails:
        lines.append(f"Criteria judged Fail ({len(fails)}):")
        lines.extend(fails)
    if records:
        lines.append(f"Judge batch {records[0]['judge_batch_id']} appended to {output_path}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.judges.run_judge",
        description="Judge generated runs with an LLM on the semantic criteria.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(PROMPTS),
        metavar="VARIANT",
        help=f"Prompt variants to judge (default: all). Choices: {', '.join(PROMPTS)}.",
    )
    parser.add_argument("--cases", nargs="+", metavar="CASE_ID", help="Case ids (default: all).")
    parser.add_argument("--limit", type=int, help="Judge only the first N selected runs.")
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"OpenRouter judge model (default: {DEFAULT_JUDGE_MODEL}; or set JUDGE_MODEL).",
    )
    parser.add_argument(
        "--judge-prompt-version",
        choices=list(JUDGE_PROMPTS),
        default=JUDGE_PROMPT_VERSION,
        help=f"Judge prompt version (default: {JUDGE_PROMPT_VERSION}).",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--batch", help="Generation batch id (or prefix); default: the latest.")
    which.add_argument("--all-batches", action="store_true", help="Judge runs from every batch.")
    parser.add_argument("--runs", type=Path, default=EVAL_RUNS_PATH, help="Runs file.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Dataset file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=JUDGE_RESULTS_PATH,
        help="JSONL file to append to (default: evals/results/judge_results.jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be judged and how many API calls it would make, then stop.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    return args


def main(argv: Sequence[str] | None = None, client: OpenAI | None = None) -> int:
    args = parse_args(argv)
    if not args.runs.exists():
        print(f"Error: {args.runs} not found. Run evals.generate_runs first.", file=sys.stderr)
        return 2

    cases = {case["case_id"]: case for case in load_cases(args.dataset)}
    unknown = [case_id for case_id in args.cases or [] if case_id not in cases]
    if unknown:
        print(f"Error: unknown case id(s): {', '.join(unknown)}.", file=sys.stderr)
        return 2

    runs = load_runs(args.runs)
    try:
        runs = runs if args.all_batches else select_batch(runs, args.batch)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    runs = select_runs(runs, args.variants, args.cases, None)
    judgeable = [run for run in runs if run.get("status") == "success" and run.get("output")]
    skipped = len(runs) - len(judgeable)
    if args.limit is not None:
        judgeable = judgeable[: args.limit]

    generators = sorted({str(run.get("model")) for run in judgeable})
    version = args.judge_prompt_version
    print(f"Judge model: {args.judge_model} · prompt {version} · temperature 0")
    print(f"Generator model(s): {', '.join(generators) or 'none'}")
    if args.judge_model in generators:
        print("Note: the judge is the same model as the generator; results may be biased.")
    if skipped:
        print(f"Skipping {skipped} run(s) without output (failed generation).")
    calls = len(judgeable)
    print(f"This will make {calls} API call{'s' if calls != 1 else ''}.")
    if args.dry_run or calls == 0:
        return 0

    if client is None:
        try:
            client = make_client()
        except RuntimeError as error:  # missing OPENROUTER_API_KEY
            print(f"Error: {error}", file=sys.stderr)
            return 1

    print()
    records = judge_runs(
        client,
        judgeable,
        cases,
        judge_model=args.judge_model,
        judge_prompt_version=version,
        output_path=args.output,
    )
    print(summarise(records, skipped, args.output))
    return 1 if any(r["status"] == "error" for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
