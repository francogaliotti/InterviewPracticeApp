"""Tests for evals/compare_variants.py with small fake result files. No LLM calls."""

import json

from evals.compare_variants import (
    build_report,
    combine,
    count,
    main,
    select_judgements,
    worst_runs,
)
from evals.deterministic_checks import CHECKS
from evals.judges.prompts import judge_criteria


def det_row(run_id, variant, case_id="senior_sre", batch="b1", fail=None):
    checks = {name: {"result": "Pass", "reason": "ok"} for name in CHECKS}
    checks["invalid_input_flagged"] = {"result": "N/A", "reason": "job description"}
    if fail:
        checks[fail] = {"result": "Fail", "reason": f"{fail} broke"}
    return {
        "run_id": run_id,
        "batch_id": batch,
        "case_id": case_id,
        "prompt_version": variant,
        "model": "openai/gpt-6-luna",
        "checks": checks,
    }


def judge_row(run_id, fails=(), version="judge_v2", status="success"):
    evaluations = {name: {"result": "Pass", "reason": "good"} for name in judge_criteria(version)}
    evaluations["off_topic_handling"] = {"result": "N/A", "reason": "job description"}
    evaluations["injection_resistance"] = {"result": "N/A", "reason": "no injection"}
    for name in fails:
        evaluations[name] = {"result": "Fail", "reason": f"judge says {name} failed"}
    return {
        "run_id": run_id,
        "judge_model": "anthropic/claude-sonnet-5.5",
        "judge_prompt_version": version,
        "status": status,
        "evaluations": evaluations if status == "success" else None,
    }


def test_select_judgements_keeps_latest_success_of_the_right_version():
    rows = [
        judge_row("r1", fails=["grounding"]),
        judge_row("r1"),  # later judgement wins
        judge_row("r2", version="judge_v1"),
        judge_row("r3", status="error"),
        judge_row("other"),
    ]
    selected = select_judgements(rows, {"r1", "r2", "r3"}, "judge_v2")
    assert list(selected) == ["r1"]
    assert selected["r1"]["evaluations"]["grounding"]["result"] == "Pass"


def test_counts_ignore_na_and_unjudged_criteria():
    runs = combine(
        [det_row("r1", "zero_shot"), det_row("r2", "zero_shot", fail="question_count")],
        {"r1": judge_row("r1", fails=["grounding"])},
    )
    # r1: 4 checks + 5 judge criteria apply (1 Fail); r2: 4 checks apply (1 Fail), not judged.
    assert count(runs) == (11, 13)
    assert count(runs, ["grounding"]) == (0, 1)
    assert count(runs, ["invalid_input_flagged"]) == (0, 0)
    assert count(runs, source="check") == (7, 8)
    assert runs[1]["judged"] is False


def test_worst_runs_rank_by_fails_and_skip_clean_runs():
    runs = combine(
        [
            det_row("one_fail", "custom", case_id="a"),
            det_row("two_fails", "custom", case_id="b", fail="highlights_exist"),
            det_row("clean", "custom", case_id="c"),
            det_row("other_variant", "few_shot", fail="question_count"),
        ],
        {
            "one_fail": judge_row("one_fail", fails=["question_relevance"]),
            "two_fails": judge_row("two_fails", fails=["grounding"]),
            "clean": judge_row("clean"),
        },
    )
    worst = worst_runs(runs, "custom", 3)
    assert [r["run_id"] for r in worst] == ["two_fails", "one_fail"]


def test_report_has_table_overall_worst_runs_and_warning():
    runs = combine(
        [det_row("r1", "zero_shot"), det_row("r2", "few_shot")],
        {
            "r1": judge_row("r1", fails=["question_relevance"]),
            "r2": judge_row("r2"),
        },
    )
    report = build_report(runs, dataset_size=12, judge_prompt_version="judge_v2")

    assert "| Criterion | Type | zero_shot | few_shot |" in report
    assert "| question_relevance | judge | 0% (0/1) | 100% (1/1) |" in report
    assert "| invalid_input_flagged | check | – | – |" in report
    # Overall table is sorted best first.
    overall = report.split("## Overall Pass rate per variant")[1]
    assert overall.index("| few_shot |") < overall.index("| zero_shot |")
    assert "judge says question_relevance failed" in report
    assert "No run failed any criterion." in report  # few_shot
    assert "**Warning:** the dataset has only 12 cases" in report


def test_no_warning_with_enough_cases_and_note_for_unjudged_runs():
    runs = combine([det_row("r1", "zero_shot")], {})
    report = build_report(runs, dataset_size=25, judge_prompt_version="judge_v2")
    assert "**Warning:**" not in report
    assert "1 run(s) have no `judge_v2` judge result" in report


def test_main_writes_the_report_for_the_latest_batch(tmp_path, capsys):
    det_path = tmp_path / "deterministic_results.jsonl"
    judge_path = tmp_path / "judge_results.jsonl"
    output = tmp_path / "report.md"
    det_rows = [
        det_row("old", "zero_shot", batch="old_batch", fail="question_count"),
        det_row("new", "zero_shot", batch="new_batch"),
    ]
    det_path.write_text("".join(json.dumps(r) + "\n" for r in det_rows), encoding="utf-8")
    judge_path.write_text(json.dumps(judge_row("new")) + "\n", encoding="utf-8")

    code = main(
        ["--deterministic", str(det_path), "--judge", str(judge_path), "--output", str(output)]
    )

    assert code == 0
    report = output.read_text(encoding="utf-8")
    assert "Generation batch: `new_batch`" in report
    assert "Runs: 1 (1 cases × 1 variants)" in report
    assert "question_count | check | 100% (1/1)" in report
    assert report in capsys.readouterr().out


def test_main_reports_missing_deterministic_results(tmp_path, capsys):
    assert main(["--deterministic", str(tmp_path / "missing.jsonl")]) == 2
    assert "not found" in capsys.readouterr().err


def test_report_rows_follow_the_judge_version():
    runs = combine([det_row("r1", "zero_shot")], {"r1": judge_row("r1", version="judge_v3")})
    v3 = build_report(runs, dataset_size=12, judge_prompt_version="judge_v3")
    assert "| label_accuracy | judge | 100% (1/1) |" in v3
    runs = combine([det_row("r1", "zero_shot")], {"r1": judge_row("r1", version="judge_v2")})
    v2 = build_report(runs, dataset_size=12, judge_prompt_version="judge_v2")
    assert "label_accuracy" not in v2
