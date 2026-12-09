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
    original casing of ``text`` is kept. Only whole words match, so "oop" is not
    found inside "Brightloop". Overlapping matches are skipped, and longer
    fragments are placed first so "machine learning" wins over "learning".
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
            # Report it only if it isn't in the text at all as a whole word;
            # if it is, it was just covered by a longer highlight.
            if _find_free(lower, fragment.lower(), []) == -1:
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
    """Return the first whole-word index of ``needle`` that doesn't overlap a taken span.

    Returns -1 if there is none.
    """
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        if _is_whole_word(haystack, needle, start, end) and all(
            end <= s or start >= e for s, e, _ in taken
        ):
            return start
        start = haystack.find(needle, start + 1)
    return -1


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _is_whole_word(haystack: str, needle: str, start: int, end: int) -> bool:
    """True if the match isn't glued to letters or digits on either side.

    The check only applies where the fragment itself starts or ends with a word
    character, so fragments like "C++" or ".NET" still match.
    """
    if _is_word_char(needle[0]) and start > 0 and _is_word_char(haystack[start - 1]):
        return False
    if _is_word_char(needle[-1]) and end < len(haystack) and _is_word_char(haystack[end]):
        return False
    return True


def split_lines(segments: list[Segment]) -> list[list[Segment]]:
    """Split segments on line breaks so each line can be rendered on its own.

    ``annotated_text`` ignores newlines, so the UI calls it once per line.
    Only plain-text segments are split; highlights are short and stay whole.
    """
    lines: list[list[Segment]] = [[]]
    for segment in segments:
        if isinstance(segment, tuple):
            lines[-1].append(segment)
            continue
        parts = segment.split("\n")
        for index, part in enumerate(parts):
            if index > 0:
                lines.append([])
            if part:
                lines[-1].append(part)
    return lines
