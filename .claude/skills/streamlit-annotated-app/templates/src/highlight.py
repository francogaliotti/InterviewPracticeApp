"""Turn a text and a list of (fragment, label) pairs into annotated_text arguments.

Pure Python, no Streamlit import, so it can be tested on its own.
"""

from dataclasses import dataclass

Segment = str | tuple[str, str, str]


@dataclass
class HighlightResult:
    segments: list[Segment]  # pass to annotated_text(...)
    not_found: list[str]  # fragments the model returned but the text doesn't contain


def build_segments(
    text: str,
    items: list[tuple[str, str]],
    colours: dict[str, str],
    default_colour: str = "#ddd",
) -> HighlightResult:
    """Highlight each fragment's first occurrence in ``text``.

    ``items`` are (fragment, label) pairs. Matching is case-insensitive and the
    original casing of ``text`` is kept. Overlapping matches are skipped, and
    longer fragments are placed first so "machine learning" wins over "learning".
    """
    lower = text.lower()
    spans: list[tuple[int, int, str]] = []
    not_found: list[str] = []

    for fragment, label in sorted(items, key=lambda item: len(item[0]), reverse=True):
        fragment = fragment.strip()
        if not fragment:
            continue
        start = _find_free(lower, fragment.lower(), spans)
        if start == -1:
            if fragment.lower() not in lower:
                not_found.append(fragment)
            continue
        spans.append((start, start + len(fragment), label))

    spans.sort()
    segments: list[Segment] = []
    cursor = 0
    for start, end, label in spans:
        if start > cursor:
            segments.append(text[cursor:start])
        segments.append((text[start:end], label, colours.get(label, default_colour)))
        cursor = end
    if cursor < len(text):
        segments.append(text[cursor:])

    return HighlightResult(segments=segments, not_found=not_found)


def _find_free(haystack: str, needle: str, taken: list[tuple[int, int, str]]) -> int:
    """Return the first index of ``needle`` that doesn't overlap a taken span, or -1."""
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        if all(end <= s or start >= e for s, e, _ in taken):
            return start
        start = haystack.find(needle, start + 1)
    return -1
