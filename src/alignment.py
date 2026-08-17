from rapidfuzz import fuzz


def find_best_matching_window(
    words: list[dict],
    target_transcript: str,
    text_key: str = "text",
    start_key: str = "start",
    start_in_ms: bool = True,
) -> tuple[float | None, float, str]:
    """
    Slide a window of len(target_transcript.split()) words across `words`,
    fuzzy-match each window against the target phrase, and return the
    best match.

    Returns: (timestamp_seconds | None, confidence 0.0-1.0, matched_window_text)

    `words` is a list of dicts, each representing one recognized word with
    at least a text field and a start-time field. Different STT backends
    name these fields differently (hence text_key/start_key), and some
    report start time in ms (AssemblyAI) vs seconds (faster-whisper) —
    hence start_in_ms.
    """
    target_word_count = len(target_transcript.split())

    if target_word_count == 0 or len(words) < target_word_count:
        return None, 0.0, ""

    best_score = 0.0
    best_start = None
    best_window_text = ""

    for i in range(len(words) - target_word_count + 1):
        window = words[i : i + target_word_count]
        window_text = " ".join(w[text_key] for w in window)
        score = fuzz.ratio(window_text.lower(), target_transcript.lower())

        if score > best_score:
            best_score = score
            best_start = window[0][start_key]
            best_window_text = window_text

    if best_start is None:
        return None, 0.0, ""

    timestamp = best_start / 1000.0 if start_in_ms else best_start
    confidence = best_score / 100.0

    return timestamp, confidence, best_window_text