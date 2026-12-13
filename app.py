"""Single-page Streamlit app. UI only: logic lives in src/."""

import logging

import streamlit as st
from annotated_text import annotated_text

from src.config import (
    MAX_INPUT_CHARS,
    MAX_MAX_TOKENS,
    MAX_TEMPERATURE,
    MAX_TOKENS,
    MIN_INPUT_CHARS,
    MIN_MAX_TOKENS,
    MIN_TEMPERATURE,
    MODEL,
    MODELS,
    SHOW_PROMPT_SELECTOR,
    TEMPERATURE,
    label_colours,
)
from src.highlight import build_segments, split_lines
from src.llm import ParameterRejectedError, analyse, make_client
from src.prompts import DEFAULT_PROMPT, PROMPT_DESCRIPTIONS, PROMPTS
from src.run_logger import log_run

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Job Description Analyser", page_icon="💼", layout="wide")


@st.cache_resource
def get_client():
    return make_client()


def record_run(text: str, run=None, error=None) -> None:
    """Append the analysis to the runs log. A logging failure never breaks the app."""
    try:
        log_run(
            text=text,
            model=st.session_state.model,
            prompt_version=st.session_state.get("prompt_version", DEFAULT_PROMPT),
            temperature=st.session_state.temperature,
            max_tokens=int(st.session_state.max_tokens),
            run=run,
            error=error,
        )
    except OSError as log_error:
        logger.warning("Could not write the runs log: %s", log_error)


st.title("💼 Job Description Analyser")
st.badge(
    "IT interview prep",
    icon=":material/computer:",
    help="Built for IT roles. Other job descriptions are still analysed, without the IT focus.",
)
st.caption(
    "Made for IT roles: software development, data, DevOps and cloud, security, QA, mobile "
    "and IT support. Paste a job description to see its required and nice-to-have skills "
    "highlighted, plus key skills, likely interview topics, a study plan and practice "
    "questions in the style of IT interviews."
)

with st.sidebar:
    st.header("Generation settings")
    model = st.radio(
        "Model",
        MODELS,
        index=MODELS.index(MODEL) if MODEL in MODELS else 0,
        key="model",
    )
    prompt_version = DEFAULT_PROMPT
    if SHOW_PROMPT_SELECTOR:
        prompt_versions = list(PROMPTS)
        prompt_version = st.radio(
            "Prompt technique",
            prompt_versions,
            index=prompt_versions.index(DEFAULT_PROMPT),
            captions=[PROMPT_DESCRIPTIONS[version] for version in prompt_versions],
            help="Which system prompt is sent to the model.",
            key="prompt_version",
        )
    temperature = st.slider(
        "Temperature",
        min_value=MIN_TEMPERATURE,
        max_value=MAX_TEMPERATURE,
        value=min(max(TEMPERATURE, MIN_TEMPERATURE), MAX_TEMPERATURE),
        step=0.05,
        help="Lower values give more consistent, focused answers.",
        key="temperature",
    )
    max_tokens = st.number_input(
        "Max tokens",
        min_value=MIN_MAX_TOKENS,
        max_value=MAX_MAX_TOKENS,
        value=MAX_TOKENS,
        step=500,
        help=f"At least {MIN_MAX_TOKENS:,} so the structured result isn't cut off.",
        key="max_tokens",
    )

if "run" not in st.session_state:
    st.session_state.run = None
    st.session_state.text = ""

text = st.text_area(
    "Job description",
    height=300,
    max_chars=MAX_INPUT_CHARS,
    placeholder="Paste the full job description here...",
)

if st.button("Analyse", type="primary"):
    if len(text.strip()) < MIN_INPUT_CHARS:
        st.warning(f"Please paste at least {MIN_INPUT_CHARS} characters of the job description.")
    else:
        try:
            with st.spinner("Analysing the job description..."):
                st.session_state.run = analyse(
                    get_client(),
                    text,
                    model=model,
                    temperature=temperature,
                    max_tokens=int(max_tokens),
                    prompt_version=prompt_version,
                )
                st.session_state.text = text
        except ParameterRejectedError as error:
            st.session_state.run = None
            record_run(text, error=error)
            st.warning(
                f"`{error.model}` doesn't accept the current **{error.parameter}** setting. "
                "Change it in the sidebar or pick another model, then try again.\n\n"
                f"Details: {error.detail}",
                title="Setting not supported",
            )
        except Exception as error:  # shown to the user instead of a traceback
            st.session_state.run = None
            record_run(text, error=error)
            st.error(f"Something went wrong: {error}")
        else:
            record_run(text, run=st.session_state.run)

run = st.session_state.run
if run is not None:
    result = run.analysis
    if not result.is_valid_input:
        st.warning(result.summary)
    else:
        st.subheader("Summary")
        st.write(result.summary)

        (
            tab_text,
            tab_skills,
            tab_topics,
            tab_plan,
            tab_questions,
        ) = st.tabs(
            [
                "Highlighted text",
                "Key skills",
                "Interview topics",
                "Study plan",
                "Interview questions",
            ]
        )

        with tab_text:
            colours, default_colour = label_colours(st.context.theme.type)
            legend = [[(label, "", colour), " "] for label, colour in colours.items()]
            annotated_text("Legend: ", *legend)

            highlighted = build_segments(
                st.session_state.text,
                [(h.fragment, h.label) for h in result.highlights],
                colours,
                default_colour,
            )
            with st.container(border=True):
                for line in split_lines(highlighted.segments):
                    if line:
                        annotated_text(*line)

            if highlighted.not_found:
                st.caption("Not found in the text: " + ", ".join(highlighted.not_found))

        with tab_skills:
            if result.key_skills:
                for skill in result.key_skills:
                    st.markdown(f"- {skill}")
            else:
                st.info("No key skills returned.")

        with tab_topics:
            if result.interview_topics:
                for topic in result.interview_topics:
                    st.markdown(f"**{topic.topic}**: {topic.why}")
            else:
                st.info("No interview topics returned.")

        with tab_plan:
            if result.study_plan:
                for number, step in enumerate(result.study_plan, start=1):
                    st.markdown(f"**{number}. {step.title}**  \n{step.details}")
            else:
                st.info("No study plan returned.")

        with tab_questions:
            if result.interview_questions:
                for number, item in enumerate(result.interview_questions, start=1):
                    st.markdown(f"**{number}.** {item.question}")
                    st.caption(f"Topic: {item.topic}")
            else:
                st.info("No interview questions returned.")

    settings = run.settings
    usage = (
        f"{run.usage.total_tokens:,} tokens "
        f"({run.usage.prompt_tokens:,} prompt + {run.usage.completion_tokens:,} completion)"
        if run.usage is not None
        else "token usage not reported"
    )
    st.caption(
        f":material/info: Model `{settings.model}` · prompt `{settings.prompt_version}` · "
        f"temperature {settings.temperature:.2f} · {usage}"
    )
