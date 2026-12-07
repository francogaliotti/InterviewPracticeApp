"""Single-page Streamlit app. UI only: logic lives in src/."""

import streamlit as st
from annotated_text import annotated_text

from src.config import LABEL_COLOURS, MAX_INPUT_CHARS, MIN_INPUT_CHARS
from src.highlight import build_segments, split_lines
from src.llm import analyse, make_client

st.set_page_config(page_title="Job Description Analyser", page_icon="💼", layout="wide")


@st.cache_resource
def get_client():
    return make_client()


st.title("💼 Job Description Analyser")
st.caption(
    "Paste a job description to see its required and nice-to-have skills highlighted, "
    "plus key skills, likely interview topics, a study plan and practice questions."
)

if "result" not in st.session_state:
    st.session_state.result = None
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
                st.session_state.result = analyse(get_client(), text)
                st.session_state.text = text
        except Exception as error:  # shown to the user instead of a traceback
            st.session_state.result = None
            st.error(f"Something went wrong: {error}")

result = st.session_state.result
if result is not None:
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
            legend = [[(label, "", colour), " "] for label, colour in LABEL_COLOURS.items()]
            annotated_text("Legend: ", *legend)

            highlighted = build_segments(
                st.session_state.text,
                [(h.fragment, h.label) for h in result.highlights],
                LABEL_COLOURS,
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
