from src.alignment import find_best_matching_window


def make_words(text_list, start_ms_step=500):
    return [{"text": t, "start": i * start_ms_step} for i, t in enumerate(text_list)]


def test_finds_exact_match():
    words = make_words(["hello", "world", "this", "is", "a", "test"])
    timestamp, confidence, matched = find_best_matching_window(
        words, "this is a test", start_in_ms=True
    )
    assert matched == "this is a test"
    assert confidence > 0.95
    assert timestamp == 1.0


def test_low_similarity_returns_low_confidence_not_none():
    words = make_words(["completely", "unrelated", "words", "here"])
    timestamp, confidence, matched = find_best_matching_window(
        words, "totally different phrase entirely", start_in_ms=True
    )
    # Alignment always returns its best guess with an honest low score —
    # deciding whether that's "good enough" is the agent's job, not this function's.
    assert timestamp is not None
    assert confidence < 0.5

def test_empty_words_list():
    timestamp, confidence, matched = find_best_matching_window(
        [], "any phrase", start_in_ms=True
    )
    assert timestamp is None
    assert confidence == 0.0


def test_seconds_vs_milliseconds_conversion():
    words = [{"text": "hi", "start": 2.5}]
    timestamp, _, _ = find_best_matching_window(words, "hi", start_in_ms=False)
    assert timestamp == 2.5