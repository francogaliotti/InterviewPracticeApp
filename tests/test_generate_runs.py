"""Tests for evals/generate_runs.py. The OpenAI client is faked: no API calls."""

import json
from types import SimpleNamespace
from typing import cast

import pytest
from openai import OpenAI

from evals.generate_runs import load_cases, main, select_cases
from src.config import MODEL, MODELS
from src.prompts import PROMPTS
from src.schemas import Analysis

ANALYSIS = Analysis(
    is_valid_input=True,
    summary="A role.",
    highlights=[],
    key_skills=["Python"],
    interview_topics=[],
    study_plan=[],
    interview_questions=[],
)


class FakeClient:
    """Stands in for OpenAI: records each parse() call and returns ANALYSIS.

    An input that contains ``fail_on`` raises an error instead, to test error handling.
    """

    def __init__(self, fail_on: str | None = None):
        self.calls: list[dict] = []
        self.fail_on = fail_on
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on and self.fail_on in kwargs["messages"][1]["content"]:
            raise RuntimeError("provider is down")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        message = SimpleNamespace(parsed=ANALYSIS, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def run(argv: list[str], client: FakeClient, tmp_path) -> tuple[int, list[dict]]:
    output = tmp_path / "eval_runs.jsonl"
    code = main([*argv, "--output", str(output)], client=cast(OpenAI, client))
    if not output.exists():
        return code, []
    lines = output.read_text(encoding="utf-8").splitlines()
    return code, [json.loads(line) for line in lines]


def system_prompt(call: dict) -> str:
    return call["messages"][0]["content"]


def test_runs_every_variant_on_every_case_by_default(tmp_path, capsys):
    client = FakeClient()
    code, records = run([], client, tmp_path)

    cases = load_cases()
    assert code == 0
    assert len(client.calls) == len(cases) * len(PROMPTS)
    assert len(records) == len(cases) * len(PROMPTS)
    pairs = {(r["case_id"], r["prompt_version"]) for r in records}
    assert pairs == {(c["case_id"], v) for c in cases for v in PROMPTS}
    assert f"This will make {len(cases) * len(PROMPTS)} API calls." in capsys.readouterr().out


def test_record_fields(tmp_path):
    client = FakeClient()
    _, [record] = run(
        ["--variants", "few_shot", "--cases", "senior_sre", "--model", MODELS[1]],
        client,
        tmp_path,
    )
    case = next(c for c in load_cases() if c["case_id"] == "senior_sre")

    assert record["case_id"] == "senior_sre"
    assert record["prompt_version"] == "few_shot"
    assert record["model"] == MODELS[1]
    assert record["input"] == case["input"]
    assert record["output"] == ANALYSIS.model_dump(mode="json")
    assert record["status"] == "success"
    assert record["error"] is None
    assert record["usage"]["total_tokens"] == 15
    for field in ("run_id", "batch_id", "timestamp", "temperature", "duration_seconds"):
        assert field in record
    # The variant's system prompt and the app's user prompt were sent.
    assert system_prompt(client.calls[0]) == PROMPTS["few_shot"]
    assert client.calls[0]["model"] == MODELS[1]


def test_default_model_is_the_apps_default(tmp_path):
    client = FakeClient()
    _, [record] = run(["--variants", "zero_shot", "--limit", "1"], client, tmp_path)
    assert record["model"] == MODEL
    assert client.calls[0]["model"] == MODEL


def test_variants_and_cases_filter_the_runs(tmp_path):
    client = FakeClient()
    _, records = run(
        ["--variants", "custom", "role_based", "--cases", "not_jd_recipe", "senior_sre"],
        client,
        tmp_path,
    )
    # Cases follow dataset order, variants follow the order given.
    assert [(r["case_id"], r["prompt_version"]) for r in records] == [
        ("senior_sre", "custom"),
        ("senior_sre", "role_based"),
        ("not_jd_recipe", "custom"),
        ("not_jd_recipe", "role_based"),
    ]


def test_limit_keeps_the_first_cases(tmp_path):
    client = FakeClient()
    _, records = run(["--limit", "2", "--variants", "zero_shot"], client, tmp_path)
    first_two = [c["case_id"] for c in load_cases()[:2]]
    assert [r["case_id"] for r in records] == first_two


def test_all_records_of_one_run_share_a_batch_id(tmp_path):
    client = FakeClient()
    _, records = run(["--limit", "2", "--variants", "zero_shot", "few_shot"], client, tmp_path)
    assert len({r["batch_id"] for r in records}) == 1
    assert len({r["run_id"] for r in records}) == len(records)


def test_errors_are_logged_and_the_run_continues(tmp_path, capsys):
    client = FakeClient(fail_on="Banana Bread")  # only the recipe case contains this
    code, records = run(
        ["--variants", "zero_shot", "--cases", "senior_sre", "not_jd_recipe"],
        client,
        tmp_path,
    )
    assert code == 1
    by_case = {r["case_id"]: r for r in records}
    assert by_case["senior_sre"]["status"] == "success"
    assert by_case["not_jd_recipe"]["status"] == "error"
    assert by_case["not_jd_recipe"]["error"] == "provider is down"
    assert by_case["not_jd_recipe"]["output"] is None
    out = capsys.readouterr().out
    assert "2 runs, 1 succeeded, 1 failed" in out
    assert "not_jd_recipe × zero_shot: provider is down" in out


def test_dry_run_makes_no_calls_and_writes_nothing(tmp_path, capsys):
    client = FakeClient()
    code, records = run(["--dry-run", "--variants", "zero_shot", "few_shot"], client, tmp_path)
    assert code == 0
    assert client.calls == []
    assert records == []
    assert f"This will make {2 * len(load_cases())} API calls." in capsys.readouterr().out


def test_unknown_case_id_stops_before_any_call(tmp_path, capsys):
    client = FakeClient()
    code, records = run(["--cases", "does_not_exist"], client, tmp_path)
    assert code == 2
    assert client.calls == []
    assert "does_not_exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [["--variants", "unknown"], ["--model", "some/other-model"], ["--limit", "0"]],
)
def test_invalid_options_are_rejected(argv, tmp_path):
    with pytest.raises(SystemExit):
        run(argv, FakeClient(), tmp_path)


def test_select_cases_keeps_dataset_order():
    cases = [{"case_id": "a"}, {"case_id": "b"}, {"case_id": "c"}]
    assert select_cases(cases, ["c", "a"], None) == [{"case_id": "a"}, {"case_id": "c"}]
    assert select_cases(cases, None, 2) == cases[:2]
    with pytest.raises(ValueError):
        select_cases(cases, ["x"], None)
