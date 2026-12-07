"""Shape of the LLM output. The API validates the response against this model."""

from typing import Literal

from pydantic import BaseModel, Field


class Highlight(BaseModel):
    fragment: str = Field(description="Exact text copied verbatim from the job description")
    label: Literal["required", "nice to have"] = Field(
        description="'required' for must-have skills, 'nice to have' for optional ones"
    )


class InterviewTopic(BaseModel):
    topic: str = Field(description="Short name of the topic")
    why: str = Field(description="One sentence on why this topic is likely to come up")


class StudyStep(BaseModel):
    title: str = Field(description="Short title of the study step")
    details: str = Field(description="What to study or practise, in 1-3 sentences")


class InterviewQuestion(BaseModel):
    question: str
    topic: str = Field(description="Skill or topic the question tests")


class Analysis(BaseModel):
    is_valid_input: bool = Field(
        description="False if the input is not a job description or asks for something else"
    )
    summary: str = Field(description="2-3 sentence summary of the role")
    highlights: list[Highlight]
    key_skills: list[str] = Field(description="The most important skills for this role")
    interview_topics: list[InterviewTopic]
    study_plan: list[StudyStep] = Field(description="Ordered steps to prepare for the interview")
    interview_questions: list[InterviewQuestion]
