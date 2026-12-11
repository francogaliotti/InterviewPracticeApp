"""Build the human review set used to calibrate the LLM judge.

Takes every Fail for the criteria where the prompt variants differ, plus a few
Passes per criterion (from different variants) to catch false passes too, and
writes evals/human_review/review_template.csv with the evidence a reviewer needs.

Run from the project root (it refuses to overwrite a file that already has
human answers unless you pass --force):

    uv run python -m evals.human_review.build_review_set
"""

import argparse
import csv
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.compare_variants import load_jsonl, select_deterministic, select_judgements
from evals.deterministic_checks import RESULTS_PATH as DETERMINISTIC_RESULTS_PATH
from evals.generate_runs import EVAL_RUNS_PATH
from evals.judges.prompts import JUDGE_PROMPT_VERSION
from evals.judges.run_judge import JUDGE_RESULTS_PATH
from src.run_logger import PROJECT_ROOT

REVIEW_DIR = PROJECT_ROOT / "evals" / "human_review"
TEMPLATE_PATH = REVIEW_DIR / "review_template.csv"

REVIEW_CRITERIA = ["question_relevance", "grounding", "skill_coverage"]
PASSES_PER_CRITERION = 2
DEFAULT_SEED = 42

COLUMNS = [
    "run_id",
    "case_id",
    "prompt_version",
    "criterion",
    "judge_result",
    "judge_reason",
    "judge_prompt_version",
    "job_description",
    "app_output",
    "human_result",
    "human_reason",
]


# --- evidence for the reviewer ------------------------------------------------------


def _questions(output: dict[str, Any]) -> list[str]:
    return [
        f"{n}. {q['question']} [topic: {q['topic']}]"
        for n, q in enumerate(output.get("interview_questions", []), start=1)
    ]


def _key_skills(output: dict[str, Any]) -> list[str]:
    return [f"- {skill}" for skill in output.get("key_skills", [])]


def _highlights(output: dict[str, Any]) -> list[str]:
    return [f'- "{h["fragment"]}" [{h["label"]}]' for h in output.get("highlights", [])]


def output_excerpt(output: dict[str, Any], criterion: str) -> str:
    """The part of the app output a reviewer needs to judge ``criterion``."""
    if criterion == "question_relevance":
        return "\n".join(["INTERVIEW QUESTIONS:", *_questions(output)])
    sections = [
        "KEY SKILLS:",
        *_key_skills(output),
        "",
        "HIGHLIGHTS:",
        *_highlights(output),
    ]
    if criterion == "grounding":
        # Grounding also covers the summary and the topics.
        topics = [f"- {t['topic']}: {t['why']}" for t in output.get("interview_topics", [])]
        sections = ["SUMMARY:", output.get("summary", ""), "", *sections, "", "TOPICS:", *topics]
    return "\n".join(sections)


# --- choosing the rows --------------------------------------------------------------


def choose_passes(
    candidates: list[dict[str, Any]], failing_cases: set[str], k: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Pick ``k`` Pass items, each from a different variant and case when possible.

    Cases that failed the same criterion under another variant come first, so the
    reviewer can compare a Pass and a Fail on the same job description.
    """
    pool = candidates[:]
    rng.shuffle(pool)
    pool.sort(key=lambda item: item["case_id"] not in failing_cases)  # stable: keeps shuffle
    chosen: list[dict[str, Any]] = []
    for item in pool:
        if len(chosen) == k:
            break
        if any(
            item["prompt_version"] == c["prompt_version"] or item["case_id"] == c["case_id"]
            for c in chosen
        ):
            continue
        chosen.append(item)
    for item in pool:  # not enough distinct ones: fill up with what is left
        if len(chosen) == k:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen


def build_rows(
    judgements: list[dict[str, Any]],
    runs_by_id: dict[str, dict[str, Any]],
    *,
    criteria: Sequence[str] = REVIEW_CRITERIA,
    passes_per_criterion: int = PASSES_PER_CRITERION,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    """Every Fail plus ``passes_per_criterion`` Passes per criterion, as CSV rows."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for criterion in criteria:
        items = [
            {
                "judgement": j,
                "run_id": j["run_id"],
                "case_id": j["case_id"],
                "prompt_version": j["prompt_version"],
                "result": j["evaluations"][criterion]["result"],
            }
            for j in judgements
            if criterion in j["evaluations"]
        ]
        fails = [i for i in items if i["result"] == "Fail"]
        passes = choose_passes(
            [i for i in items if i["result"] == "Pass"],
            {str(i["case_id"]) for i in fails},
            passes_per_criterion,
            rng,
        )
        selected = sorted(fails + passes, key=lambda i: (i["case_id"], i["prompt_version"]))
        for item in selected:
            judgement = item["judgement"]
            run = runs_by_id[item["run_id"]]
            rows.append(
                {
                    "run_id": item["run_id"],
                    "case_id": item["case_id"],
                    "prompt_version": item["prompt_version"],
                    "criterion": criterion,
                    "judge_result": item["result"],
                    "judge_reason": judgement["evaluations"][criterion]["reason"],
                    "judge_prompt_version": judgement["judge_prompt_version"],
                    "job_description": run["input"],
                    "app_output": output_excerpt(run["output"], criterion),
                    "human_result": "",
                    "human_reason": "",
                }
            )
    return rows


def has_human_answers(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        return any(
            (row.get("human_result") or "").strip() or (row.get("human_reason") or "").strip()
            for row in csv.DictReader(file)
        )


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --- command line -------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.human_review.build_review_set",
        description="Build the human review CSV used to calibrate the LLM judge.",
    )
    parser.add_argument("--batch", help="Generation batch id or prefix (default: the latest).")
    parser.add_argument(
        "--judge-prompt-version",
        default=JUDGE_PROMPT_VERSION,
        help=f"Judge prompt version (default: {JUDGE_PROMPT_VERSION}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed for picking Passes.")
    parser.add_argument("--runs", type=Path, default=EVAL_RUNS_PATH, help="Runs file.")
    parser.add_argument(
        "--deterministic", type=Path, default=DETERMINISTIC_RESULTS_PATH, help="For the batch."
    )
    parser.add_argument("--judge", type=Path, default=JUDGE_RESULTS_PATH, help="Judge results.")
    parser.add_argument("--output", type=Path, default=TEMPLATE_PATH, help="CSV to write.")
    parser.add_argument(
        "--force", action="store_true", help="Overwrite the CSV even if it has human answers."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if has_human_answers(args.output) and not args.force:
        print(
            f"Error: {args.output} already has human answers. Use --force to overwrite it.",
            file=sys.stderr,
        )
        return 2
    for path in (args.runs, args.deterministic, args.judge):
        if not path.exists():
            print(f"Error: {path} not found.", file=sys.stderr)
            return 2

    batch_rows = select_deterministic(load_jsonl(args.deterministic), args.batch)
    run_ids = {row["run_id"] for row in batch_rows}
    judgements = select_judgements(load_jsonl(args.judge), run_ids, args.judge_prompt_version)
    runs_by_id = {
        run["run_id"]: run for run in load_jsonl(args.runs) if run.get("run_id") in judgements
    }
    if not judgements:
        print("Error: no judge results for that batch and judge prompt version.", file=sys.stderr)
        return 2

    rows = build_rows(list(judgements.values()), runs_by_id, seed=args.seed)
    write_csv(rows, args.output)

    print(f"Wrote {len(rows)} rows to {args.output}")
    for criterion in REVIEW_CRITERIA:
        mine = [r for r in rows if r["criterion"] == criterion]
        fails = sum(r["judge_result"] == "Fail" for r in mine)
        passes = [
            f"{r['case_id']} × {r['prompt_version']}" for r in mine if r["judge_result"] == "Pass"
        ]
        print(f"  {criterion}: {fails} Fail + {len(passes)} Pass ({'; '.join(passes)})")
    print("Next: fill in human_result (Pass or Fail) and human_reason, then run")
    print("  uv run python -m evals.human_review.calibration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
