---
name: streamlit-annotated-app
description: Scaffolds a single-page Streamlit app (no authentication) that sends
  user text to an LLM via OpenRouter and shows the result with st-annotated-text,
  highlighting exact fragments of the original text. Use when the user asks to
  create or start a Streamlit app, especially one that highlights, annotates or
  marks parts of a text (skills in a job description, entities, keywords).
argument-hint: "[short description of what the app should analyse]"
---

# Streamlit app with annotated text (no auth)

Build a single-page Streamlit app where the user pastes text, an LLM analyses
it, and the app shows the original text with the relevant fragments
highlighted using `st-annotated-text`.

App to build: $ARGUMENTS

## Scope

- **No authentication.** Do not add login, users, sessions or auth libraries.
  The only secret is the OpenRouter API key.
- Single page (`app.py`). No `pages/` folder unless the user asks.
- If the request doesn't say what the app analyses or which labels to
  highlight, ask before writing code.

## Step 1: Set up the project

If there is no `pyproject.toml`, run `uv init`. Then:

```bash
uv add streamlit st-annotated-text openai pydantic python-dotenv
uv add --dev pytest ruff
```

Create `.env.example` with `OPENROUTER_API_KEY=` and make sure `.env` and
`.streamlit/secrets.toml` are in `.gitignore`. Never write a real key.

If the project already has files, keep them and only add what is missing.

## Step 2: Copy and adapt the templates

Copy the files from `.claude/skills/streamlit-annotated-app/templates/` into
the project root, without overwriting existing files:

```text
app.py                  # UI: input, spinner, annotated result
src/__init__.py
src/config.py           # model name, base URL, labels and colours
src/schemas.py          # Pydantic model for the LLM output
src/llm.py              # OpenRouter client + structured-output call
src/prompts.py          # system prompt (with delimiters and defences)
src/highlight.py        # turns text + fragments into annotated_text args
tests/test_highlight.py
```

Then adapt them to the requested app:

- `src/config.py`: labels and colours for this use case.
- `src/schemas.py`: fields the app needs besides the highlights.
- `src/prompts.py`: the task instructions.
- `app.py`: titles, input labels and extra result sections.

Keep `src/highlight.py` logic as it is unless the user asks otherwise.

## Step 3: Follow the rules

Read `references/annotated-text.md` for the component API and the
highlighting pattern, and follow these rules:

- **Highlights come from exact fragments.** The LLM must return each
  fragment copied verbatim from the input. `src/highlight.py` only highlights
  fragments it can find in the text; fragments not found are listed
  separately as "not found in the text" (a sign the model invented them).
- **UI vs logic:** `app.py` only renders. Logic in `src/` must not import
  `streamlit`, so it can be tested without running the app.
- **Structured output:** the LLM returns JSON validated with the Pydantic
  model in `src/schemas.py`. Never parse free text by hand.
- **Defensive system prompt:** keep the user text inside delimiters, tell the
  model to treat it as data, stay on topic and decline other requests.
- **Errors:** show `st.error(...)` for API or validation errors and
  `st.warning(...)` for empty or too-short input. No raw tracebacks.
- **Reruns:** keep the last result in `st.session_state` so it survives
  reruns; call the LLM only when the user clicks the button.

## Step 4: Check it works

1. `uv run pytest` (tests must pass without calling the real API).
2. `uv run ruff check --fix . && uv run ruff format .`
3. Start the app and check that it boots:
   `bash .claude/skills/streamlit-annotated-app/scripts/smoke_test.sh`

Fix any failure before finishing.

## Step 5: Report

Summarise: files created, how to set the API key, how to run the app
(`uv run streamlit run app.py`), and what the user should customise next.
