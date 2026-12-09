from src.highlight import build_segments, split_lines

COLOURS = {"required": "#8ef", "nice to have": "#faa"}


def test_highlights_fragment_and_keeps_surrounding_text():
    result = build_segments("We need Python and Docker.", [("Python", "required")], COLOURS)
    assert result.segments == ["We need ", ("Python", "required", "#8ef"), " and Docker."]
    assert result.not_found == []


def test_matching_is_case_insensitive_and_keeps_original_casing():
    result = build_segments("Experience with POSTGRESQL", [("postgresql", "required")], COLOURS)
    assert result.segments[1] == ("POSTGRESQL", "required", "#8ef")


def test_fragment_not_in_text_is_reported():
    result = build_segments("We need Python.", [("Kubernetes", "required")], COLOURS)
    assert result.segments == ["We need Python."]
    assert result.not_found == ["Kubernetes"]


def test_longer_fragment_wins_over_overlapping_shorter_one():
    text = "Knowledge of machine learning is a plus."
    items = [("learning", "required"), ("machine learning", "nice to have")]
    result = build_segments(text, items, COLOURS)
    assert ("machine learning", "nice to have", "#faa") in result.segments
    assert ("learning", "required", "#8ef") not in result.segments


def test_unknown_label_uses_default_colour():
    result = build_segments("Go is used.", [("Go", "other")], COLOURS)
    assert result.segments[0] == ("Go", "other", "#ddd")


def test_empty_fragments_are_ignored():
    result = build_segments("Some text.", [("  ", "required")], COLOURS)
    assert result.segments == ["Some text."]
    assert result.not_found == []


def test_split_lines_breaks_plain_text_and_keeps_highlights():
    result = build_segments("Skills:\n- Python\n\nBonus: Go", [("Python", "required")], COLOURS)
    lines = split_lines(result.segments)
    assert lines == [
        ["Skills:"],
        ["- ", ("Python", "required", "#8ef")],
        [],
        ["Bonus: Go"],
    ]


def test_split_lines_without_newlines_returns_one_line():
    assert split_lines(["just text"]) == [["just text"]]


def test_label_colours_follow_theme():
    from src.config import LABEL_COLOURS, LABEL_COLOURS_DARK, label_colours

    assert label_colours("dark")[0] is LABEL_COLOURS_DARK
    assert label_colours("light")[0] is LABEL_COLOURS
    assert label_colours(None)[0] is LABEL_COLOURS
    assert LABEL_COLOURS_DARK.keys() == LABEL_COLOURS.keys()


def test_fragment_inside_another_word_is_not_highlighted():
    text = "Junior developer at Brightloop. Solid OOP skills."
    result = build_segments(text, [("oop", "required")], COLOURS)
    assert result.segments == [
        "Junior developer at Brightloop. Solid ",
        ("OOP", "required", "#8ef"),
        " skills.",
    ]
    assert result.not_found == []


def test_fragment_only_found_inside_a_word_is_reported_as_not_found():
    result = build_segments("We are Brightloop.", [("oop", "required")], COLOURS)
    assert result.segments == ["We are Brightloop."]
    assert result.not_found == ["oop"]


def test_fragments_with_symbols_still_match():
    text = "Experience with C++ and .NET, plus Node.js."
    items = [("C++", "required"), (".NET", "required"), ("Node.js", "nice to have")]
    result = build_segments(text, items, COLOURS)
    assert ("C++", "required", "#8ef") in result.segments
    assert (".NET", "required", "#8ef") in result.segments
    assert ("Node.js", "nice to have", "#faa") in result.segments
