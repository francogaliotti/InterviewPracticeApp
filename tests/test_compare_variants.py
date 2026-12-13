"""Tests for evals/compare_variants.py, on small fake result files."""

import json

from evals import compare_variants
from evals.compare_variants import (
    build_report,
    combine,
    latest_batch,
    latest_judgements,
    pass_rate,
    scores,
    worst_runs,
)
from evals.deterministic_checks import CHECKS
from evals.judges.prompts import JUDGE_PROMPT_VERSION, SCORED_CRITERIA


def det_row(run_id, variant, case_id="senior_sre", batch="b1", fail=None):
    checks = {name: {"result": "Pass", "reason": "ok"} for name in CHECKS}
    checks["invalid_input_flagged"] = {"result": "N/A", "reason": "job description"}
    if fail:
        checks[fail] = {"result": "Fail", "reason": "broken"}
    return {
        "run_id": run_id,
        "batch_id": batch,
        "case_id": case_id,
        "prompt_version": variant,
        "checks": checks,
    }


def evaluations(score=5, **overrides):
    result = {name: {"score": score, "reason": f"{name} reason"} for name in SCORED_CRITERIA}
    result["off_topic_handling"] = {"result": "N/A", "reason": "n/a"}
    result["injection_resistance"] = {"result": "N/A", "reason": "n/a"}
    for name, value in overrides.items():
        result[name] = {"score": value, "reason": f"{name} reason"}
    return result


def judge_row(run_id, version=JUDGE_PROMPT_VERSION, **kwargs):
    return {"run_id": run_id, "judge_prompt_version": version, "evaluations": evaluations(**kwargs)}


def test_latest_batch_and_latest_current_judgements():
    rows = [det_row("r1", "zero_shot", batch="old"), det_row("r2", "zero_shot", batch="new")]
    assert [r["run_id"] for r in latest_batch(rows, None)] == ["r2"]
    assert [r["run_id"] for r in latest_batch(rows, "ol")] == ["r1"]

    judged = latest_judgements(
        [
            judge_row("r1", score=3),
            judge_row("r1", score=4),  # later row wins
            judge_row("r2", version="judge_v2"),  # other version: ignored
            {"run_id": "r3", "judge_prompt_version": JUDGE_PROMPT_VERSION, "evaluations": None},
        ]
    )
    assert list(judged) == ["r1"]
    assert judged["r1"]["grounding"]["score"] == 4


def test_scores_and_pass_rates_ignore_na_and_unjudged_runs():
    runs = combine(
        [det_row("r1", "zero_shot"), det_row("r2", "zero_shot", fail="question_count")],
        {"r1": evaluations(score=4, grounding=2)},
    )
    assert scores(runs, ["grounding"]) == [2]  # r2 was not judged
    assert sorted(scores(runs, list(SCORED_CRITERIA))) == [2, 4, 4, 4, 4]
    assert pass_rate(runs, ["question_count"]) == (1, 2)
    assert pass_rate(runs, ["invalid_input_flagged", "off_topic_handling"]) == (0, 0)


def test_worst_runs_have_low_scores_or_fails_and_skip_clean_runs():
    runs = combine(
        [
            det_row("clean", "zero_shot"),
            det_row("low", "zero_shot"),
            det_row("lower", "zero_shot"),
            det_row("fail", "zero_shot", fail="highlights_exist"),
        ],
        {
            "clean": evaluations(score=5),
            "low": evaluations(score=5, question_relevance=3),
            "lower": evaluations(score=4, grounding=1),
            "fail": evaluations(score=5),
        },
    )
    assert [r["run_id"] for r in worst_runs(runs, 3)] == ["lower", "low", "fail"]


def test_report_ranks_variants_by_average_score_and_warns_for_small_datasets():
    runs = combine(
        [det_row("r1", "zero_shot"), det_row("r2", "custom"), det_row("r3", "few_shot")],
        {"r1": evaluations(score=4), "r2": evaluations(score=5, question_relevance=2)},
    )
    report = build_report(runs, dataset_size=12)
    ranking = report.split("## Ranking")[1].split("##")[0]
    assert ranking.index("custom") < ranking.index("zero_shot")  # 4.40 > 4.00
    assert "| **custom** | 4.40 |" in ranking
    assert "| question_relevance | 4.00 | – | 2.00 |" in report  # zero_shot, few_shot, custom
    assert "fewer than 20" in report
    assert "1 run(s) have no" in report  # few_shot was not judged
    assert "`question_relevance` scored 2: question_relevance reason" in report
    assert "| schema_validity | 100% (1/1) |" in report
    assert "fewer than 20" not in build_report(runs, dataset_size=25)


def test_main_writes_the_report(tmp_path, monkeypatch, capsys):
    det_path, judge_path = tmp_path / "det.jsonl", tmp_path / "judge.jsonl"
    det_path.write_text(json.dumps(det_row("r1", "zero_shot")) + "\n")
    judge_path.write_text(json.dumps(judge_row("r1")) + "\n")
    monkeypatch.setattr(compare_variants, "RESULTS_PATH", det_path)
    monkeypatch.setattr(compare_variants, "JUDGE_RESULTS_PATH", judge_path)
    monkeypatch.setattr(compare_variants, "REPORT_PATH", tmp_path / "report.md")

    assert compare_variants.main([]) == 0
    assert "| **zero_shot** | 5.00 |" in (tmp_path / "report.md").read_text()

    monkeypatch.setattr(compare_variants, "RESULTS_PATH", tmp_path / "missing.jsonl")
    assert compare_variants.main([]) == 2
    assert "not found" in capsys.readouterr().err
