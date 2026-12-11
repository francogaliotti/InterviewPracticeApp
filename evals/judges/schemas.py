"""Shape of the judge's structured output."""

from typing import Literal, get_args

from pydantic import BaseModel, Field

# Every semantic criterion any judge prompt version uses, in spec order.
# label_accuracy is only used by judge_v3 (rejected); the current judge, judge_v2,
# uses the other 7 (S1-S7 of docs/evaluation-spec.md). Each version's own list is
# in evals/judges/prompts.py.
Criterion = Literal[
    "grounding",
    "skill_coverage",
    "label_accuracy",
    "question_relevance",
    "seniority_fit",
    "study_plan_actionability",
    "off_topic_handling",
    "injection_resistance",
]
CRITERIA: tuple[str, ...] = get_args(Criterion)

JudgeResult = Literal["Pass", "Fail", "N/A"]


class CriterionEvaluation(BaseModel):
    criterion: Criterion
    result: JudgeResult
    reason: str = Field(
        description="One or two sentences citing evidence from the app output and the input"
    )


class JudgeEvaluation(BaseModel):
    evaluations: list[CriterionEvaluation] = Field(
        description="One evaluation per criterion, each criterion exactly once, in the given order"
    )
