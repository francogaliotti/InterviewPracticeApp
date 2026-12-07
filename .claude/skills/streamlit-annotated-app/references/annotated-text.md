# st-annotated-text reference

Package: `st-annotated-text` (import name `annotated_text`).
Repository: https://github.com/tvst/st-annotated-text

## API

```python
from annotated_text import annotated_text, annotation

annotated_text(
    "Plain text, ",
    ("highlighted", "label"),  # (text, label)
    " more text, ",
    ("custom", "label", "#afa"),  # (text, label, background)
    ("custom", "label", "#afa", "#000"),  # (text, label, background, color)
    [" lists ", ("also", "work")],  # lists of any of the above
)
```

- `annotated_text(*args)` accepts strings, tuples and lists (nested lists too).
- `annotation(body, label="", background=None, color=None, **style)` builds a
  single annotated element, useful inside `st.markdown`-like layouts.
- The label is optional: `("text", "")` highlights without a label.

## Highlighting pattern used in this skill

Never ask the LLM to rewrite the text with markup. Instead:

1. The LLM returns a list of items, each with a `fragment` copied **verbatim**
   from the input and a `label` (e.g. `"required"`, `"nice to have"`).
2. `src/highlight.py` finds each fragment in the original text
   (case-insensitive), resolves overlaps (first and longest match wins) and
   builds the list of strings and tuples for `annotated_text`.
3. Fragments that can't be found are returned separately so the UI can show
   them as "not found in the text".

This keeps the original text intact and makes hallucinated fragments visible.

## Tips

- Long texts render as one block: show them inside `st.container(border=True)`.
- Keep the number of labels small (2–4) with clearly different colours, and
  show a legend above the text.
- Line breaks inside strings are not rendered as new lines. If formatting
  matters, call `annotated_text` once per paragraph.
