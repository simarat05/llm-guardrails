from app.guards.grounding import split_sentences


def test_splits_sentences_but_not_decimals():
    assert split_sentences("The library opens at 8. It closes at 22! Any questions? Fine.") == [
        "The library opens at 8.", "It closes at 22!", "Any questions?", "Fine.",
    ]