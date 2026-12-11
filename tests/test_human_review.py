"""Tests for evals/human_review/ with small fake data. No LLM calls."""

import csv

import pytest

from evals.human_review.build_review_set import (
    COLUMNS,
    build_rows,
    has_human_answers,
    output_excerpt,
    write_csv,
)
from evals.human_review.calibration import (
    calibrate,
    format_report,
    main,
    normalise_human_result,
    rejudge_rows,
)

OUTPUT = {
    "is_valid_input": True,
    "summary": "A senior SRE role.",
    "highlights": [{"fragment": "Kubernetes", "label": "required"}],
    "key_skills": ["Kubernetes", "Terraform"],
    "interview_topics": [{"topic": "Incidents", "why": "The role leads incidents."}],
    "study_plan": [],
    "interview_questions": [
        {"question": "How do you run a postmortem?", "topic": "Incidents"},
        {"question": "Why Terraform?", "topic": "Terraform"},
    ],
}

VARIANTS = ["zero_shot", "few_shot", "chain_of_thought", "role_based", "custom"]
CASES = ["case_a", "case_b", "case_c"]


def judgement(run_id, case_id, variant, results):
    evaluations = {
        name: {"result": result, "reason": f"{name} is {result}"}
        for name, result in results.items()
    }
    return {
        "run_id": run_id,
        "case_id": case_id,
        "prompt_version": variant,
        "judge_prompt_version": "judge_v2",
        "evaluations": evaluations,
    }


def fake_data(fail_question_relevance=("case_a", "custom")):
    """15 judged runs (3 cases × 5 variants); everything passes except one run."""
    judgements, runs = [], {}
    for case_id in CASES:
        for variant in VARIANTS:
            run_id = f"{case_id}-{variant}"
            failing = (case_id, variant) == fail_question_relevance
            judgements.append(
                judgement(
                    run_id,
                    case_id,
                    variant,
                    {
                        "grounding": "Pass",
                        "skill_coverage": "Pass",
                        "question_relevance": "Fail" if failing else "Pass",
                        "off_topic_handling": "N/A",
                    },
                )
            )
            runs[run_id] = {"run_id": run_id, "input": f"Job text {case_id}", "output": OUTPUT}
    return judgements, runs


# --- building the review set ----------------------------------------------------


def test_excerpts_show_the_evidence_for_each_criterion():
    questions = output_excerpt(OUTPUT, "question_relevance")
    assert "1. How do you run a postmortem? [topic: Incidents]" in questions
    assert "2. Why Terraform? [topic: Terraform]" in questions
    assert "KEY SKILLS" not in questions

    coverage = output_excerpt(OUTPUT, "skill_coverage")
    assert "- Terraform" in coverage and '- "Kubernetes" [required]' in coverage
    assert "SUMMARY" not in coverage

    grounding = output_excerpt(OUTPUT, "grounding")
    assert "A senior SRE role." in grounding
    assert "- Incidents: The role leads incidents." in grounding
    assert '- "Kubernetes" [required]' in grounding


def test_every_fail_plus_two_passes_per_criterion_from_different_variants():
    judgements, runs = fake_data()
    rows = build_rows(judgements, runs)

    by_criterion = {
        c: [r for r in rows if r["criterion"] == c]
        for c in ("question_relevance", "grounding", "skill_coverage")
    }
    relevance = by_criterion["question_relevance"]
    assert [r["judge_result"] for r in relevance].count("Fail") == 1
    for criterion, items in by_criterion.items():
        passes = [r for r in items if r["judge_result"] == "Pass"]
        assert len(passes) == 2, criterion
        assert passes[0]["prompt_version"] != passes[1]["prompt_version"]
    # Passes for a failing criterion prefer the case that failed under another variant.
    assert any(r["case_id"] == "case_a" for r in relevance if r["judge_result"] == "Pass")
    assert len(rows) == 1 + 2 * 3
    assert all(r["criterion"] != "off_topic_handling" for r in rows)


def test_rows_have_all_columns_and_empty_human_fields():
    judgements, runs = fake_data()
    rows = build_rows(judgements, runs)
    fail = next(r for r in rows if r["judge_result"] == "Fail")
    assert list(fail) == COLUMNS
    assert fail["run_id"] == "case_a-custom"
    assert fail["judge_reason"] == "question_relevance is Fail"
    assert fail["job_description"] == "Job text case_a"
    assert fail["app_output"].startswith("INTERVIEW QUESTIONS:")
    assert fail["human_result"] == "" and fail["human_reason"] == ""


def test_same_seed_gives_the_same_rows():
    judgements, runs = fake_data()
    assert build_rows(judgements, runs, seed=7) == build_rows(judgements, runs, seed=7)


def test_csv_round_trip_keeps_multiline_cells_and_detects_answers(tmp_path):
    judgements, runs = fake_data()
    rows = build_rows(judgements, runs)
    path = tmp_path / "review.csv"
    write_csv(rows, path)
    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == rows
    assert not has_human_answers(path)

    rows[0]["human_result"] = "Pass"
    write_csv(rows, path)
    assert has_human_answers(path)


# --- calibration ----------------------------------------------------------------


def review_row(criterion, judge, human, reason="", case_id="case_a", variant="custom"):
    return {
        "run_id": f"{case_id}-{variant}-{criterion}",
        "case_id": case_id,
        "prompt_version": variant,
        "criterion": criterion,
        "judge_result": judge,
        "judge_reason": f"judge thinks {judge}",
        "human_result": human,
        "human_reason": reason,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Pass", "Pass"), (" fail ", "Fail"), ("P", "Pass"), ("f", "Fail"), ("", None), ("  ", None)],
)
def test_human_results_are_normalised(value, expected):
    assert normalise_human_result(value) == expected


def test_unknown_human_result_is_rejected():
    with pytest.raises(ValueError):
        normalise_human_result("maybe")


def test_agreement_false_passes_and_false_fails():
    rows = [
        review_row("question_relevance", "Fail", "Fail"),
        review_row("question_relevance", "Fail", "Pass", "Behavioural questions are fine"),
        review_row("question_relevance", "Pass", "Pass"),
        review_row("question_relevance", "Pass", "", ""),  # not reviewed yet
        review_row("grounding", "Pass", "Fail", "Invents Rust"),
    ]
    stats, pending, problems = calibrate(rows)

    assert problems == []
    assert pending == 1
    relevance = stats["question_relevance"]
    assert relevance.reviewed == 3
    assert relevance.agreements == 2
    assert relevance.false_fails == 1 and relevance.false_passes == 0
    assert stats["grounding"].false_passes == 1
    assert stats["grounding"].agreement_rate == 0

    report = format_report(stats, pending)
    assert "67% (2/3)" in report
    assert "1/2 judge Fails" in report  # 2 judge Fails reviewed, 1 of them wrong
    assert "1 row(s) have no human_result yet" in report
    assert "Disagreements (2):" in report
    assert "false fail" in report and "false pass" in report
    assert "human Pass: Behavioural questions are fine" in report
    assert "judge Pass: judge thinks Pass" in report


def test_main_handles_bad_values_and_empty_review(tmp_path, capsys):
    path = tmp_path / "review.csv"
    columns = list(review_row("grounding", "Pass", "Pass"))

    def write(rows):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    write([review_row("grounding", "Pass", "")])
    assert main(["--review", str(path)]) == 0
    assert "No rows reviewed yet" in capsys.readouterr().out

    write([review_row("grounding", "Pass", "yes")])
    assert main(["--review", str(path)]) == 2
    assert "line 2" in capsys.readouterr().err

    write([review_row("grounding", "Pass", "Pass")])
    assert main(["--review", str(path)]) == 0
    assert "100% (1/1)" in capsys.readouterr().out


def test_rows_can_be_rejudged_with_another_judge_version():
    rows = [
        review_row("question_relevance", "Fail", "Pass", case_id="a"),
        review_row("skill_coverage", "Fail", "Pass", case_id="b"),
        review_row("skill_coverage", "Pass", "Fail", case_id="c"),
        review_row("grounding", "Fail", "Pass", case_id="missing"),
    ]

    def evaluations(**results):
        return {name: {"result": r, "reason": f"v3 {name}"} for name, r in results.items()}

    judgements = {
        rows[0]["run_id"]: evaluations(question_relevance="Pass"),
        rows[1]["run_id"]: evaluations(skill_coverage="Pass", label_accuracy="Pass"),
        rows[2]["run_id"]: evaluations(skill_coverage="Pass", label_accuracy="Fail"),
    }
    updated, missing = rejudge_rows(rows, judgements, "judge_v3")

    assert [r["judge_result"] for r in updated] == ["Pass", "Pass", "Fail"]
    assert updated[0]["judge_reason"] == "v3 question_relevance"
    # The old skill_coverage answer is compared with v3 skill_coverage AND label_accuracy.
    assert "label_accuracy Fail: v3 label_accuracy" in updated[2]["judge_reason"]
    assert all(r["judge_prompt_version"] == "judge_v3" for r in updated)
    assert missing == ["missing × custom · grounding"]

    stats, _, _ = calibrate(updated)
    assert stats["question_relevance"].agreements == 1
    assert stats["skill_coverage"].agreements == 2
