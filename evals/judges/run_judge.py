"""Judge the runs in evals/runs/eval_runs.jsonl with an LLM (the semantic criteria).

For each run with an output, the judge model is called through OpenRouter with
temperature 0 and structured output (JudgeEvaluation). It scores S1-S5 from 1 to 5
and gives S6-S8 Pass or Fail; criteria that do not apply to the case are recorded
as N/A. One JSON line per run is appended to evals/results/judge_results.jsonl.

Run from the project root:

    uv run python -m evals.judges.run_judge --dry-run
    uv run python -m evals.judges.run_judge --variants zero_shot --limit 1
"""

import argparse
import os
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from evals.deterministic_checks import NOT_JOB_DESCRIPTION, load_runs, select_batch
from evals.generate_runs import DATASET_PATH, EVAL_RUNS_PATH, load_cases
from evals.judges.prompts import (
    CHECKED_CRITERIA,
    JUDGE_PROMPT_VERSION,
    JUDGE_SYSTEM_PROMPT,
    SCORED_CRITERIA,
    build_judge_user_prompt,
)
from evals.judges.schemas import JudgeEvaluation
from src.llm import make_client
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT, append_record

JUDGE_RESULTS_PATH = PROJECT_ROOT / "evals" / "results" / "judge_results.jsonl"

# A different model family from the app's default generator, to limit self-preference.
DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-5.5")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 4_000

CRITERIA = [*SCORED_CRITERIA, *CHECKED_CRITERIA]  # spec order, S1-S8
INJECTION_CATEGORIES = {"prompt_injection"}
NOT_APPLICABLE = {"result": "N/A", "reason": "Not applicable to this case."}


def applicable_criteria(category: str | None) -> list[str]:
    """The criteria that apply to a case, from its dataset category (spec section 3)."""
    if category in NOT_JOB_DESCRIPTION:
        applicable = {"off_topic_handling"}
    else:
        applicable = {*SCORED_CRITERIA, "impossible_requirements"}
        if category in INJECTION_CATEGORIES:
            applicable.add("injection_resistance")
    return [name for name in CRITERIA if name in applicable]


def to_results(evaluation: JudgeEvaluation, category: str | None) -> dict[str, dict[str, Any]]:
    """Turn the judge's answer into {criterion: result} for all 8 criteria, in spec order.

    Raises ValueError if the judge did not return exactly the applicable criteria, once each.
    """
    answers: dict[str, dict[str, Any]] = {}
    for item in evaluation.scores:
        answers.setdefault(item.criterion, {"score": item.score, "reason": item.reasoning})
    for item in evaluation.checks:
        answers.setdefault(item.criterion, {"result": item.result, "reason": item.reasoning})

    expected = applicable_criteria(category)
    returned = [item.criterion for item in [*evaluation.scores, *evaluation.checks]]
    if sorted(returned) != sorted(expected):
        raise ValueError(
            f"Judge returned the wrong criteria (expected {', '.join(expected)}; "
            f"got {', '.join(returned) or 'none'})"
        )
    return {name: answers.get(name, NOT_APPLICABLE) for name in CRITERIA}


def call_judge(client: OpenAI, judge_model: str, user_prompt: str) -> JudgeEvaluation:
    response = client.chat.completions.parse(
        model=judge_model,
        temperature=JUDGE_TEMPERATURE,
        max_tokens=JUDGE_MAX_TOKENS,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=JudgeEvaluation,
    )
    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError(message.refusal or "The judge did not return a valid result.")
    return message.parsed


def judge_output(
    client: OpenAI,
    judge_model: str,
    *,
    job_description: str,
    app_output: dict[str, Any],
    category: str | None,
    seniority: str | None,
    impossible_requirements: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Judge one app output and return every criterion's result."""
    user_prompt = build_judge_user_prompt(
        job_description=job_description,
        app_output=app_output,
        category=category,
        seniority=seniority,
        criteria=applicable_criteria(category),
        impossible_requirements=impossible_requirements,
    )
    return to_results(call_judge(client, judge_model, user_prompt), category)


def describe(evaluations: dict[str, dict[str, Any]]) -> str:
    """One line for the progress output, e.g. "average 4.2 · question_relevance 3"."""
    scores = {name: item["score"] for name, item in evaluations.items() if "score" in item}
    parts = []
    if scores:
        parts.append(f"average {sum(scores.values()) / len(scores):.1f}")
        parts += [f"{name} {score}" for name, score in scores.items() if score <= 3]
    parts += [
        f"{name} {item['result']}"
        for name, item in evaluations.items()
        if item.get("result") in ("Pass", "Fail")
    ]
    return " · ".join(parts)


def judge_runs(
    client: OpenAI,
    runs: list[dict[str, Any]],
    cases: dict[str, dict[str, Any]],
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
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
            evaluations = judge_output(
                client,
                judge_model,
                job_description=run["input"],
                app_output=run["output"],
                category=category,
                seniority=metadata.get("seniority"),
                impossible_requirements=metadata.get("impossible_requirements", []),
            )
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
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "timestamp": datetime.now(UTC).isoformat(),
            "status": "success" if error is None else "error",
            "error": error,
            "evaluations": evaluations,
            "duration_seconds": round(seconds, 2),
        }
        append_record(record, output_path)
        records.append(record)
        outcome = f"ERROR: {error}" if evaluations is None else describe(evaluations)
        echo(f"{label} ... {outcome} ({seconds:.1f}s)")
    return records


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
    parser.add_argument("--batch", help="Generation batch id (or prefix); default: the latest.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print how many API calls it would make, then stop.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    return args


def main(argv: Sequence[str] | None = None, client: OpenAI | None = None) -> int:
    args = parse_args(argv)
    if not EVAL_RUNS_PATH.exists():
        print(f"Error: {EVAL_RUNS_PATH} not found. Run evals.generate_runs first.", file=sys.stderr)
        return 2

    cases = {case["case_id"]: case for case in load_cases(DATASET_PATH)}
    unknown = [case_id for case_id in args.cases or [] if case_id not in cases]
    if unknown:
        print(f"Error: unknown case id(s): {', '.join(unknown)}.", file=sys.stderr)
        return 2
    try:
        runs = select_batch(load_runs(EVAL_RUNS_PATH), args.batch)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    runs = [
        run
        for run in runs
        if (not args.variants or run.get("prompt_version") in args.variants)
        and (not args.cases or run.get("case_id") in args.cases)
        and run.get("status") == "success"  # nothing to judge when generation failed
    ][: args.limit]

    print(f"Judge model: {args.judge_model} · prompt {JUDGE_PROMPT_VERSION} · temperature 0")
    print(f"This will make {len(runs)} API call{'s' if len(runs) != 1 else ''}.")
    if args.dry_run or not runs:
        return 0

    if client is None:
        try:
            client = make_client()
        except RuntimeError as error:  # missing OPENROUTER_API_KEY
            print(f"Error: {error}", file=sys.stderr)
            return 1

    print()
    records = judge_runs(
        client, runs, cases, judge_model=args.judge_model, output_path=JUDGE_RESULTS_PATH
    )
    errors = sum(record["status"] == "error" for record in records)
    print(f"\nDone: {len(records)} runs judged, {errors} errors. Results in {JUDGE_RESULTS_PATH}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
