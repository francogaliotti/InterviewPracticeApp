"""Single-page Streamlit app. UI only: logic lives in src/."""

import streamlit as st
from annotated_text import annotated_text

from src.config import LABEL_COLOURS, MAX_INPUT_CHARS, MIN_INPUT_CHARS
from src.highlight import build_segments
from src.llm import analyse, make_client

st.set_page_config(page_title="Text Analyzer", page_icon="📝", layout="wide")


@st.cache_resource
def get_client():
    return make_client()


st.title("📝 Text Analyzer")
st.caption("Paste a text to get a summary and its key fragments highlighted.")

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.text = ""

text = st.text_area("Your text", height=250, max_chars=MAX_INPUT_CHARS)

if st.button("Analyse", type="primary"):
    if len(text.strip()) < MIN_INPUT_CHARS:
        st.warning(f"Please paste at least {MIN_INPUT_CHARS} characters.")
    else:
        try:
            with st.spinner("Analysing..."):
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

        st.subheader("Highlighted text")
        legend = [((label, "", colour), " ") for label, colour in LABEL_COLOURS.items()]
        annotated_text("Legend: ", *legend)

        highlighted = build_segments(
            st.session_state.text,
            [(h.fragment, h.label) for h in result.highlights],
            LABEL_COLOURS,
        )
        with st.container(border=True):
            annotated_text(*highlighted.segments)

        if highlighted.not_found:
            st.caption("Not found in the text: " + ", ".join(highlighted.not_found))
