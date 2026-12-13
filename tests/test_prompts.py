"""Checks on the prompt variants. Pure Python: no API calls."""

from datetime import date

import pytest

from src.config import LABEL_COLOURS, NUM_INTERVIEW_QUESTIONS
from src.highlight import build_segments
from src.prompts import (
    DEFAULT_PROMPT,
    FEW_SHOT_EXAMPLES,
    IT_DOMAIN,
    PROMPT_DESCRIPTIONS,
    PROMPTS,
    REALISTIC_REQUIREMENTS,
    SAFETY_RULES,
    build_user_prompt,
)

EXPECTED_VERSIONS = ["zero_shot", "few_shot", "chain_of_thought", "role_based", "custom"]


def test_all_techniques_are_registered():
    assert list(PROMPTS) == EXPECTED_VERSIONS
    assert DEFAULT_PROMPT in PROMPTS


def test_every_version_has_a_description():
    assert set(PROMPT_DESCRIPTIONS) == set(PROMPTS)


def test_variants_are_all_different():
    assert len(set(PROMPTS.values())) == len(PROMPTS)


@pytest.mark.parametrize("version", EXPECTED_VERSIONS)
def test_every_variant_keeps_the_safety_rules(version):
    prompt = PROMPTS[version]
    assert SAFETY_RULES in prompt
    # Safety rules come last so they are not overridden by anything after them.
    assert prompt.rstrip().endswith(SAFETY_RULES)


@pytest.mark.parametrize("version", EXPECTED_VERSIONS)
def test_every_variant_describes_the_task(version):
    prompt = PROMPTS[version]
    assert f"exactly {NUM_INTERVIEW_QUESTIONS}" in " ".join(prompt.lower().split())
    for label in LABEL_COLOURS:
        assert f'"{label}"' in prompt
    assert "{" + "seniority" + "}" not in prompt  # placeholder was filled in


def test_safety_rules_cover_the_defences():
    rules = SAFETY_RULES.lower()
    assert "<user_text>" in rules  # delimiters
    assert "only as data" in rules  # data, not instructions
    assert "politely decline" in rules  # off-topic requests
    assert "ignore them" in rules  # embedded instructions


def test_user_prompt_wraps_text_in_delimiters():
    assert build_user_prompt("hello") == "<user_text>\nhello\n</user_text>"


def test_user_prompt_gives_today_outside_the_delimiters():
    prompt = build_user_prompt("hello", today=date(2026, 12, 13))
    assert prompt == "Today's date: 2026-12-13\n\n<user_text>\nhello\n</user_text>"


@pytest.mark.parametrize("version", EXPECTED_VERSIONS)
def test_every_variant_has_the_it_focus_before_the_shared_rules(version):
    prompt = PROMPTS[version]
    assert IT_DOMAIN in prompt
    assert prompt.index(IT_DOMAIN) < prompt.index(REALISTIC_REQUIREMENTS)


def test_it_focus_covers_questions_study_plan_and_non_it_roles():
    focus = " ".join(IT_DOMAIN.split())
    assert "system design, for mid-level and senior roles only" in focus
    assert "never ask generic HR questions" in focus
    assert "something to do at a keyboard" in focus
    assert "If the role is not an IT role, analyse it normally" in focus


@pytest.mark.parametrize("version", EXPECTED_VERSIONS)
def test_every_variant_checks_for_impossible_requirements(version):
    prompt = PROMPTS[version]
    assert REALISTIC_REQUIREMENTS in prompt
    assert prompt.index(REALISTIC_REQUIREMENTS) < prompt.index(SAFETY_RULES)


def test_impossible_requirement_rule_keeps_the_analysis_and_warns_in_the_summary():
    rule = " ".join(REALISTIC_REQUIREMENTS.split())
    assert "Today's date is given before the <user_text> tags" in rule
    assert "still highlight and analyse it as written" in rule
    assert "add one sentence at the end of the summary" in rule
    assert "Show the warning only in the summary" in rule
    assert "not ones that are just demanding" in rule


def test_role_based_prompt_uses_a_recruiter_persona():
    assert "technical recruiter" in PROMPTS["role_based"]


def test_chain_of_thought_keeps_reasoning_out_of_the_output():
    prompt = PROMPTS["chain_of_thought"]
    assert "step by step" in prompt
    assert "Do not include this reasoning in the output" in prompt


def test_few_shot_prompt_contains_its_examples():
    prompt = PROMPTS["few_shot"]
    for text, analysis in FEW_SHOT_EXAMPLES:
        assert build_user_prompt(text) in prompt
        assert analysis.model_dump_json() in prompt


def test_few_shot_examples_follow_the_rules_they_teach():
    """A bad example would teach the model the wrong thing, so check it like real output."""
    valid = [analysis for _, analysis in FEW_SHOT_EXAMPLES if analysis.is_valid_input]
    invalid = [analysis for _, analysis in FEW_SHOT_EXAMPLES if not analysis.is_valid_input]
    assert valid and invalid

    for text, analysis in FEW_SHOT_EXAMPLES:
        if analysis.is_valid_input:
            assert len(analysis.interview_questions) == NUM_INTERVIEW_QUESTIONS
            questions = [q.question.lower() for q in analysis.interview_questions]
            assert len(set(questions)) == len(questions)
            pairs: list[tuple[str, str]] = [(h.fragment, h.label) for h in analysis.highlights]
            assert build_segments(text, pairs, LABEL_COLOURS).not_found == []
        else:
            assert analysis.highlights == []
            assert analysis.key_skills == []
            assert analysis.interview_topics == []
            assert analysis.study_plan == []
            assert analysis.interview_questions == []
