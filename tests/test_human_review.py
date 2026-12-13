"""Tests for the human review set and the judge-vs-human score comparison."""

import csv

import pytest

from evals.human_review import build_review_set, calibration
from evals.human_review.build_review_set import (
    COLUMNS,
    REVIEW_CRITERIA,
    build_rows,
    has_human_answers,
    output_excerpt,
    spread,
)
from evals.human_review.calibration import format_report, reviewed_rows

OUTPUT = {
    "summary": "A backend role.",
    "highlights": [{"fragment": "Python", "label": "required"}],
    "key_skills": ["Python"],
    "interview_topics": [{"topic": "APIs", "why": "It builds APIs."}],
    "interview_questions": [{"question": "How do you design a REST API?", "topic": "APIs"}],
}


def fake_data(n=10):
    """``n`` judged runs whose scores go 1, 2, 3, 4, 5, 1, 2, ..."""
    judgements, runs = {}, {}
    for i in range(n):
        run_id = f"r{i}"
        score = i % 5 + 1
        judgements[run_id] = {
            name: {"score": score, "reason": f"reason {score}"} for name in REVIEW_CRITERIA
        }
        runs[run_id] = {
            "run_id": run_id,
            "case_id": f"case_{i}",
            "prompt_version": "zero_shot",
            "input": "Backend developer. Python required.",
            "output": OUTPUT,
        }
    return judgements, runs


def test_excerpts_show_the_evidence_for_each_criterion():
    assert "1. How do you design a REST API?" in output_excerpt(OUTPUT, "question_relevance")
    coverage = output_excerpt(OUTPUT, "skill_coverage")
    assert '"Python" [required]' in coverage and "SUMMARY" not in coverage
    grounding = output_excerpt(OUTPUT, "grounding")
    assert "SUMMARY:" in grounding and "- APIs: It builds APIs." in grounding


def test_spread_picks_evenly_from_lowest_to_highest():
    assert spread(list(range(11)), 6) == [0, 2, 4, 6, 8, 10]
    assert spread([1, 2], 6) == [1, 2]


def test_rows_cover_the_judge_scores_from_low_to_high():
    judgements, runs = fake_data()
    rows = build_rows(judgements, runs)
    assert len(rows) == 6 * len(REVIEW_CRITERIA)
    first = [row["judge_score"] for row in rows if row["criterion"] == "question_relevance"]
    assert first[0] == 1 and first[-1] == 5 and first == sorted(first)
    assert set(rows[0]) == set(COLUMNS)
    assert rows[0]["human_score"] == "" and rows[0]["human_reason"] == ""


def review(*rows):
    base = {"run_id": "r1abcdefgh", "case_id": "case_a", "prompt_version": "custom"}
    return [
        {
            **base,
            "criterion": c,
            "judge_score": str(j),
            "judge_reason": "judge says",
            "human_score": str(h),
            "human_reason": "human says",
        }
        for c, j, h in rows
    ]


def test_report_shows_agreement_and_big_differences():
    rows = review(
        ("grounding", 5, 5),
        ("grounding", 4, 3),
        ("question_relevance", 5, 2),  # judge 3 points more lenient
    )
    report = format_report(reviewed_rows(rows))
    assert "grounding           2         50%         100%      +0.50" in report
    assert "question_relevance  1         0%          0%        +3.00" in report
    assert "Differences of 2 points or more (1):" in report
    assert "judge 5: judge says" in report and "human 2: human says" in report


def test_empty_human_scores_are_skipped_and_bad_values_rejected():
    rows = review(("grounding", 5, ""), ("grounding", 4, 4))
    assert len(reviewed_rows(rows)) == 1
    with pytest.raises(ValueError, match="line 2"):
        reviewed_rows(review(("grounding", 5, "Pass")))


def test_csv_round_trip_and_main(tmp_path, monkeypatch, capsys):
    path = tmp_path / "review.csv"
    monkeypatch.setattr(calibration, "TEMPLATE_PATH", path)
    judgements, runs = fake_data()
    rows = build_rows(judgements, runs)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert not has_human_answers(path)
    assert calibration.main() == 0
    assert "No rows reviewed yet" in capsys.readouterr().out

    saved = list(csv.DictReader(path.open()))
    saved[0]["human_score"] = "1"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(saved)
    assert has_human_answers(path)
    assert calibration.main() == 0
    assert "Judge vs human scores" in capsys.readouterr().out


def test_old_review_files_are_detected(tmp_path, monkeypatch, capsys):
    path = tmp_path / "old.csv"
    path.write_text(
        "run_id,criterion,judge_result,human_result,human_reason\nr1,grounding,Pass,Fail,x\n"
    )
    monkeypatch.setattr(calibration, "TEMPLATE_PATH", path)
    assert calibration.main() == 2
    assert "older judge" in capsys.readouterr().err
    assert has_human_answers(path)  # so build_review_set will not overwrite it without --force
    monkeypatch.setattr(build_review_set, "TEMPLATE_PATH", path)
    assert build_review_set.main([]) == 2
