"""Build the human review set used to check the LLM judge's scores.

For each reviewed criterion it picks runs spread across the judge's scores, from
the lowest to the highest, and writes evals/human_review/review_template.csv with
the evidence a reviewer needs. The reviewer gives their own score from 1 to 5.

Run from the project root (it refuses to overwrite a file that already has human
answers unless you pass --force):

    uv run python -m evals.human_review.build_review_set
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.compare_variants import latest_batch, latest_judgements, load_jsonl
from evals.deterministic_checks import RESULTS_PATH as DETERMINISTIC_RESULTS_PATH
from evals.generate_runs import EVAL_RUNS_PATH
from evals.judges.run_judge import JUDGE_RESULTS_PATH
from src.run_logger import PROJECT_ROOT

TEMPLATE_PATH = PROJECT_ROOT / "evals" / "human_review" / "review_template.csv"

REVIEW_CRITERIA = ["question_relevance", "grounding", "skill_coverage"]
ROWS_PER_CRITERION = 6

COLUMNS = [
    "run_id",
    "case_id",
    "prompt_version",
    "criterion",
    "judge_score",
    "judge_reason",
    "job_description",
    "app_output",
    "human_score",
    "human_reason",
]


def output_excerpt(output: dict[str, Any], criterion: str) -> str:
    """The part of the app output a reviewer needs to score ``criterion``."""
    if criterion == "question_relevance":
        questions = output.get("interview_questions", [])
        return "\n".join(
            ["INTERVIEW QUESTIONS:", *(f"{n}. {q['question']}" for n, q in enumerate(questions, 1))]
        )
    lines = [
        "KEY SKILLS:",
        *(f"- {skill}" for skill in output.get("key_skills", [])),
        "",
        "HIGHLIGHTS:",
        *(f'- "{h["fragment"]}" [{h["label"]}]' for h in output.get("highlights", [])),
    ]
    if criterion == "grounding":  # grounding also covers the summary and the topics
        topics = [f"- {t['topic']}: {t['why']}" for t in output.get("interview_topics", [])]
        lines = ["SUMMARY:", output.get("summary", ""), "", *lines, "", "TOPICS:", *topics]
    return "\n".join(lines)


def spread[T](items: list[T], k: int) -> list[T]:
    """``k`` items evenly spaced through ``items`` (all of them if there are fewer)."""
    if len(items) <= k:
        return items
    step = (len(items) - 1) / (k - 1)
    return [items[round(i * step)] for i in range(k)]


def build_rows(
    judgements: dict[str, dict[str, Any]],
    runs_by_id: dict[str, dict[str, Any]],
    rows_per_criterion: int = ROWS_PER_CRITERION,
) -> list[dict[str, Any]]:
    """For each criterion, runs spread from the judge's lowest score to its highest."""
    rows = []
    for criterion in REVIEW_CRITERIA:
        scored = [
            (evaluations[criterion], runs_by_id[run_id])
            for run_id, evaluations in judgements.items()
            if "score" in evaluations.get(criterion, {}) and run_id in runs_by_id
        ]
        scored.sort(
            key=lambda pair: (pair[0]["score"], pair[1]["case_id"], pair[1]["prompt_version"])
        )
        for item, run in spread(scored, rows_per_criterion):
            rows.append(
                {
                    "run_id": run["run_id"],
                    "case_id": run["case_id"],
                    "prompt_version": run["prompt_version"],
                    "criterion": criterion,
                    "judge_score": item["score"],
                    "judge_reason": item["reason"],
                    "job_description": run["input"],
                    "app_output": output_excerpt(run["output"], criterion),
                    "human_score": "",
                    "human_reason": "",
                }
            )
    return rows


def has_human_answers(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        return any(
            any(
                (row.get(column) or "").strip()
                for column in ("human_score", "human_result", "human_reason")
            )
            for row in csv.DictReader(file)
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.human_review.build_review_set",
        description="Build the human review CSV used to check the LLM judge.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing human answers.")
    args = parser.parse_args(argv)

    if has_human_answers(TEMPLATE_PATH) and not args.force:
        print(f"Error: {TEMPLATE_PATH} already has human answers. Use --force.", file=sys.stderr)
        return 2
    for path in (EVAL_RUNS_PATH, DETERMINISTIC_RESULTS_PATH, JUDGE_RESULTS_PATH):
        if not path.exists():
            print(f"Error: {path} not found.", file=sys.stderr)
            return 2

    batch = {row["run_id"] for row in latest_batch(load_jsonl(DETERMINISTIC_RESULTS_PATH), None)}
    judgements = {
        run_id: evaluations
        for run_id, evaluations in latest_judgements(load_jsonl(JUDGE_RESULTS_PATH)).items()
        if run_id in batch
    }
    runs_by_id = {
        run["run_id"]: run for run in load_jsonl(EVAL_RUNS_PATH) if run["run_id"] in judgements
    }
    rows = build_rows(judgements, runs_by_id)
    if not rows:
        print("Error: no judge results for the latest batch.", file=sys.stderr)
        return 2

    with TEMPLATE_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {TEMPLATE_PATH}")
    print("Next: fill in human_score (1-5) and human_reason, then run")
    print("  uv run python -m evals.human_review.calibration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
