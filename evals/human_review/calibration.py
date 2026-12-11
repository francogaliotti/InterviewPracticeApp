"""Compare the LLM judge with the human answers in review_template.csv.

For each criterion it prints the agreement rate, the false passes (judge Pass,
human Fail) and the false fails (judge Fail, human Pass), then lists every
disagreement with both reasons. Rows without a human_result are skipped.

Run from the project root after filling in human_result and human_reason:

    uv run python -m evals.human_review.calibration
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from evals.human_review.build_review_set import TEMPLATE_PATH

PASS, FAIL = "Pass", "Fail"
# Accepted spellings in the human_result column.
HUMAN_VALUES = {"pass": PASS, "p": PASS, "fail": FAIL, "f": FAIL}


@dataclass
class CriterionStats:
    reviewed: int = 0
    agreements: int = 0
    false_passes: int = 0  # judge Pass, human Fail
    false_fails: int = 0  # judge Fail, human Pass
    judge_passes: int = 0
    judge_fails: int = 0
    disagreements: list[dict[str, str]] = field(default_factory=list)

    @property
    def agreement_rate(self) -> float:
        return self.agreements / self.reviewed if self.reviewed else 0.0


def normalise_human_result(value: str) -> str | None:
    """Return "Pass", "Fail" or None (not reviewed yet). Raises ValueError for anything else."""
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned not in HUMAN_VALUES:
        raise ValueError(f"'{value}' is not Pass or Fail")
    return HUMAN_VALUES[cleaned]


def load_review(path: Path) -> list[dict[str, str]]:
    # utf-8-sig also reads files saved with a byte-order mark (e.g. by Excel).
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def calibrate(rows: list[dict[str, str]]) -> tuple[dict[str, CriterionStats], int, list[str]]:
    """Return (stats per criterion in file order, rows not reviewed, invalid-value problems)."""
    stats: dict[str, CriterionStats] = {}
    pending = 0
    problems: list[str] = []
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        criterion = row["criterion"]
        stats.setdefault(criterion, CriterionStats())
        try:
            human = normalise_human_result(row.get("human_result") or "")
        except ValueError as error:
            problems.append(f"line {line} ({row['case_id']} × {row['prompt_version']}): {error}")
            continue
        if human is None:
            pending += 1
            continue

        judge = row["judge_result"]
        s = stats[criterion]
        s.reviewed += 1
        s.judge_passes += judge == PASS
        s.judge_fails += judge == FAIL
        if judge == human:
            s.agreements += 1
            continue
        if judge == PASS:
            s.false_passes += 1
        else:
            s.false_fails += 1
        s.disagreements.append({**row, "human_result": human})
    return stats, pending, problems


def _total(stats: dict[str, CriterionStats]) -> CriterionStats:
    total = CriterionStats()
    for s in stats.values():
        total.reviewed += s.reviewed
        total.agreements += s.agreements
        total.false_passes += s.false_passes
        total.false_fails += s.false_fails
        total.judge_passes += s.judge_passes
        total.judge_fails += s.judge_fails
    return total


def format_report(stats: dict[str, CriterionStats], pending: int) -> str:
    header = ["criterion", "reviewed", "agreement", "false passes", "false fails"]

    def line(name: str, s: CriterionStats) -> list[str]:
        if not s.reviewed:
            return [name, "0", "–", "–", "–"]
        return [
            name,
            str(s.reviewed),
            f"{s.agreement_rate:.0%} ({s.agreements}/{s.reviewed})",
            f"{s.false_passes}/{s.judge_passes} judge Passes",
            f"{s.false_fails}/{s.judge_fails} judge Fails",
        ]

    table = [header, *(line(name, s) for name, s in stats.items()), line("all", _total(stats))]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    rendered = [
        "  ".join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip() for row in table
    ]
    rendered.insert(1, "  ".join("-" * w for w in widths))

    out = ["Judge vs human calibration", "", *rendered]
    if pending:
        out += ["", f"{pending} row(s) have no human_result yet and were skipped."]

    disagreements = [d for s in stats.values() for d in s.disagreements]
    out += ["", f"Disagreements ({len(disagreements)}):"]
    if not disagreements:
        out.append("  none")
    for d in disagreements:
        kind = "false pass" if d["judge_result"] == PASS else "false fail"
        human_reason = (d.get("human_reason") or "").strip() or "(no reason given)"
        out += [
            "",
            f"- {d['criterion']} · {d['case_id']} × {d['prompt_version']} "
            f"(run {d['run_id'][:8]}) · {kind}",
            f"  judge {d['judge_result']}: {d['judge_reason']}",
            f"  human {d['human_result']}: {human_reason}",
        ]
    return "\n".join(out)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.human_review.calibration",
        description="Measure how often the LLM judge agrees with human reviewers.",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=TEMPLATE_PATH,
        help="Filled-in review CSV (default: evals/human_review/review_template.csv).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.review.exists():
        print(f"Error: {args.review} not found. Run build_review_set first.", file=sys.stderr)
        return 2

    stats, pending, problems = calibrate(load_review(args.review))
    if problems:
        print("Error: some human_result values are not Pass or Fail:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    if not any(s.reviewed for s in stats.values()):
        print(f"No rows reviewed yet: fill in human_result in {args.review}.")
        return 0

    print(format_report(stats, pending))
    return 0


if __name__ == "__main__":
    sys.exit(main())
