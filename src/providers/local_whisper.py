from faster_whisper import WhisperModel
from src.providers.base import CutPointProvider
from src.models import CutPointResult, SourceMethod
from src.alignment import find_best_matching_window

# Loaded once per process, not per call — model loading is the slow part
_model_cache: dict[str, WhisperModel] = {}


def _get_model(model_size: str = "base") -> WhisperModel:
    if model_size not in _model_cache:
        _model_cache[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _model_cache[model_size]


class LocalWhisperProvider(CutPointProvider):
    name = "local_whisper"

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size

    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        try:
            model = _get_model(self.model_size)
        except Exception as e:
            return CutPointResult(
                method=SourceMethod.LOCAL_WHISPER,
                success=False,
                reason=f"Failed to load local Whisper model '{self.model_size}': {e}",
            )

        try:
            segments, info = model.transcribe(video_path, word_timestamps=True)

            words = []
            for segment in segments:
                for w in segment.words:
                    words.append({"text": w.word.strip(), "start": w.start})

        except Exception as e:
            return CutPointResult(
                method=SourceMethod.LOCAL_WHISPER,
                success=False,
                reason=f"Local Whisper transcription failed: {e}",
            )

        if not words:
            return CutPointResult(
                method=SourceMethod.LOCAL_WHISPER,
                success=False,
                reason="Local Whisper produced no recognizable words (silent or unintelligible audio)",
            )

        timestamp, confidence, matched_text = find_best_matching_window(
            words, target_transcript, text_key="text", start_key="start", start_in_ms=False
        )

        if timestamp is None:
            return CutPointResult(
                method=SourceMethod.LOCAL_WHISPER,
                success=False,
                reason="Transcribed audio locally but target phrase not found in it",
            )

        return CutPointResult(
            method=SourceMethod.LOCAL_WHISPER,
            success=True,
            timestamp=timestamp,
            confidence=confidence,
            reason=f"Local Whisper matched target phrase to '{matched_text}' with {confidence:.0%} similarity",
            raw_data={"matched_window": matched_text, "word_count": len(words), "model_size": self.model_size},
        )