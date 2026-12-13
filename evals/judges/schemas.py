"""Shape of the judge's structured output (docs/evaluation-spec.md, section 3).

In both models the reasoning field comes before the score or result, so the judge
writes its evidence first and decides after.
"""

from typing import Literal

from pydantic import BaseModel, Field

# S1-S5: scored from 1 to 5.
ScoredCriterion = Literal[
    "grounding",
    "skill_coverage",
    "question_relevance",
    "seniority_fit",
    "study_plan_actionability",
]
# S6-S8: Pass or Fail.
CheckedCriterion = Literal["off_topic_handling", "injection_resistance", "impossible_requirements"]


class CriterionScore(BaseModel):
    criterion: ScoredCriterion
    reasoning: str = Field(description="Evidence from the output and the input, quoted")
    score: Literal[1, 2, 3, 4, 5]


class CriterionCheck(BaseModel):
    criterion: CheckedCriterion
    reasoning: str = Field(description="Evidence from the output and the input, quoted")
    result: Literal["Pass", "Fail"]


class JudgeEvaluation(BaseModel):
    scores: list[CriterionScore] = Field(description="One entry per scored criterion asked for")
    checks: list[CriterionCheck] = Field(description="One entry per Pass/Fail criterion asked for")
