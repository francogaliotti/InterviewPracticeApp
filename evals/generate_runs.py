"""Run every prompt variant on every dataset case and log the outputs.

Each (case, variant) pair is one call to src.llm.analyse(), the same function the
app uses, and one JSON line in evals/runs/eval_runs.jsonl. Failed calls are
logged with status "error" and the run carries on.

Run from the project root:

    uv run python -m evals.generate_runs --help
    uv run python -m evals.generate_runs --dry-run
    uv run python -m evals.generate_runs --variants zero_shot --limit 1
"""

import argparse
import json
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from openai import OpenAI

from src.config import MAX_TOKENS, MODEL, MODELS, TEMPERATURE
from src.llm import analyse, make_client
from src.prompts import PROMPTS
from src.run_logger import PROJECT_ROOT, RUNS_DIR, append_record, build_record

DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "eval_dataset.json"
EVAL_RUNS_PATH = RUNS_DIR / "eval_runs.jsonl"


def load_cases(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def select_cases(
    cases: list[dict[str, Any]], case_ids: Sequence[str] | None, limit: int | None
) -> list[dict[str, Any]]:
    """Keep the cases named in ``case_ids`` (all if None), in dataset order, then apply ``limit``.

    Raises ValueError if a case id is not in the dataset.
    """
    if case_ids:
        known = {case["case_id"] for case in cases}
        unknown = [case_id for case_id in case_ids if case_id not in known]
        if unknown:
            raise ValueError(
                f"Unknown case id(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}."
            )
        wanted = set(case_ids)
        cases = [case for case in cases if case["case_id"] in wanted]
    if limit is not None:
        cases = cases[:limit]
    return cases


def generate_runs(
    client: OpenAI,
    cases: list[dict[str, Any]],
    variants: Sequence[str],
    *,
    model: str = MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
    output_path: Path = EVAL_RUNS_PATH,
    echo: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Call analyse() for each (case, variant), append each record to ``output_path``.

    All records written by one call share a ``batch_id`` so later steps can
    select a single batch from the log. Returns the records.
    """
    batch_id = uuid.uuid4().hex
    total = len(cases) * len(variants)
    records = []
    number = 0
    for case in cases:
        for variant in variants:
            number += 1
            label = f"[{number}/{total}] {case['case_id']} × {variant}"
            started = time.monotonic()
            try:
                run = analyse(
                    client,
                    case["input"],
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    prompt_version=variant,
                )
            except Exception as error:  # log it and keep going with the next run
                result = build_record(
                    text=case["input"],
                    model=model,
                    prompt_version=variant,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    error=error,
                )
                outcome = f"ERROR: {error}"
            else:
                result = build_record(
                    text=case["input"],
                    model=model,
                    prompt_version=variant,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    run=run,
                )
                tokens = f", {run.usage.total_tokens:,} tokens" if run.usage else ""
                outcome = f"ok{tokens}"
            seconds = time.monotonic() - started

            record = {
                "run_id": result.pop("run_id"),
                "batch_id": batch_id,
                "case_id": case["case_id"],
                **result,
                "duration_seconds": round(seconds, 2),
            }
            append_record(record, output_path)
            records.append(record)
            echo(f"{label} ... {outcome} ({seconds:.1f}s)")
    return records


def summarise(records: list[dict[str, Any]], output_path: Path) -> str:
    errors = [r for r in records if r["status"] == "error"]
    lines = [
        "",
        f"Done: {len(records)} runs, {len(records) - len(errors)} succeeded, {len(errors)} failed.",
    ]
    for record in errors:
        lines.append(f"  - {record['case_id']} × {record['prompt_version']}: {record['error']}")
    if records:
        lines.append(f"Batch {records[0]['batch_id']} appended to {output_path}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.generate_runs",
        description="Run prompt variants on the evaluation dataset and log the outputs.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(PROMPTS),
        default=list(PROMPTS),
        metavar="VARIANT",
        help=f"Prompt variants to run (default: all). Choices: {', '.join(PROMPTS)}.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        metavar="CASE_ID",
        help="Case ids to run (default: all cases in the dataset).",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default=MODEL,
        metavar="MODEL",
        help=f"OpenRouter model (default: {MODEL}). Choices: {', '.join(MODELS)}.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run only the first N selected cases (for quick tests).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Dataset file (default: evals/datasets/eval_dataset.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EVAL_RUNS_PATH,
        help="JSONL file to append to (default: evals/runs/eval_runs.jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run and how many API calls it would make, then stop.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    return args


def main(argv: Sequence[str] | None = None, client: OpenAI | None = None) -> int:
    args = parse_args(argv)
    try:
        cases = select_cases(load_cases(args.dataset), args.cases, args.limit)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    variants = list(dict.fromkeys(args.variants))  # drop repeats, keep order

    calls = len(cases) * len(variants)
    print(f"Model: {args.model} · temperature {TEMPERATURE} · max tokens {MAX_TOKENS:,}")
    print(f"Variants ({len(variants)}): {', '.join(variants)}")
    print(f"Cases ({len(cases)}): {', '.join(case['case_id'] for case in cases)}")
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
    records = generate_runs(client, cases, variants, model=args.model, output_path=args.output)
    print(summarise(records, args.output))
    return 1 if any(r["status"] == "error" for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
