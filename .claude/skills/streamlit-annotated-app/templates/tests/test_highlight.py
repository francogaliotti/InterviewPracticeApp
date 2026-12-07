from src.highlight import build_segments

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
