"""Compare the LLM judge's scores with the human scores in review_template.csv.

For each criterion it prints how many rows were reviewed, how often the judge
gave exactly the same score, how often it was within 1 point, and the average
difference (judge minus human: positive means the judge is more lenient). It then
lists every row where the two scores differ by 2 or more, with both reasons.
Rows without a human_score are skipped.

Run from the project root after filling in human_score and human_reason:

    uv run python -m evals.human_review.calibration
"""

import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from evals.human_review.build_review_set import TEMPLATE_PATH

BIG_DIFFERENCE = 2


def load_review(path: Path) -> list[dict[str, str]]:
    # utf-8-sig also reads files saved with a byte-order mark (e.g. by Excel).
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def reviewed_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The rows with a human score. Raises ValueError for a value that is not 1-5."""
    reviewed = []
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        value = (row.get("human_score") or "").strip()
        if not value:
            continue
        if value not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"line {line}: human_score '{value}' is not a number from 1 to 5")
        reviewed.append(row)
    return reviewed


def format_report(rows: list[dict[str, str]]) -> str:
    def stats(name: str, group: list[dict[str, str]]) -> list[str]:
        differences = [int(r["judge_score"]) - int(r["human_score"]) for r in group]
        exact = sum(d == 0 for d in differences)
        close = sum(abs(d) <= 1 for d in differences)
        return [
            name,
            str(len(group)),
            f"{exact / len(group):.0%}",
            f"{close / len(group):.0%}",
            f"{mean(differences):+.2f}",
        ]

    criteria = list(dict.fromkeys(row["criterion"] for row in rows))
    table = [
        ["criterion", "reviewed", "same score", "within 1", "judge - human"],
        *(stats(name, [r for r in rows if r["criterion"] == name]) for name in criteria),
        stats("all", rows),
    ]
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    out = ["Judge vs human scores", ""]
    out += [
        "  ".join(v.ljust(w) for v, w in zip(line, widths, strict=True)).rstrip() for line in table
    ]

    big = [r for r in rows if abs(int(r["judge_score"]) - int(r["human_score"])) >= BIG_DIFFERENCE]
    out += ["", f"Differences of {BIG_DIFFERENCE} points or more ({len(big)}):"]
    if not big:
        out.append("  none")
    for r in big:
        out += [
            "",
            f"- {r['criterion']} · {r['case_id']} × {r['prompt_version']} (run {r['run_id'][:8]})",
            f"  judge {r['judge_score']}: {r['judge_reason']}",
            f"  human {r['human_score']}: {(r.get('human_reason') or '').strip() or '(no reason)'}",
        ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    if not TEMPLATE_PATH.exists():
        print(f"Error: {TEMPLATE_PATH} not found. Run build_review_set first.", file=sys.stderr)
        return 2
    rows = load_review(TEMPLATE_PATH)
    if rows and "human_score" not in rows[0]:
        print(
            f"Error: {TEMPLATE_PATH} was built for an older judge (no human_score column). "
            "Rebuild it with: uv run python -m evals.human_review.build_review_set --force",
            file=sys.stderr,
        )
        return 2
    try:
        reviewed = reviewed_rows(rows)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if not reviewed:
        print(f"No rows reviewed yet: fill in human_score in {TEMPLATE_PATH}.")
        return 0
    print(format_report(reviewed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
