from pydub import AudioSegment
from pydub.silence import detect_silence
from src.providers.base import CutPointProvider
from src.models import CutPointResult, SourceMethod


class SilenceDetectionProvider(CutPointProvider):
    name = "silence_detection"

    def __init__(self, min_silence_len_ms: int = 400, silence_thresh_db: int = -40):
        self.min_silence_len_ms = min_silence_len_ms
        self.silence_thresh_db = silence_thresh_db

    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        try:
            audio = AudioSegment.from_file(video_path)
        except Exception as e:
            return CutPointResult(
                method=SourceMethod.SILENCE_DETECTION,
                success=False,
                reason=f"Could not extract/decode audio track: {e}",
            )

        try:
            silent_ranges = detect_silence(
                audio,
                min_silence_len=self.min_silence_len_ms,
                silence_thresh=self.silence_thresh_db,
            )
        except Exception as e:
            return CutPointResult(
                method=SourceMethod.SILENCE_DETECTION,
                success=False,
                reason=f"Silence detection failed: {e}",
            )

        if not silent_ranges:
            return CutPointResult(
                method=SourceMethod.SILENCE_DETECTION,
                success=False,
                reason=f"No silence gaps found (threshold={self.silence_thresh_db}dB, "
                       f"min_len={self.min_silence_len_ms}ms) — audio may be continuous speech or music",
            )

        # Pick the longest silence as the most likely "real" pause (sentence/paragraph break)
        # rather than a micro-gap between fast words.
        longest = max(silent_ranges, key=lambda r: r[1] - r[0])
        gap_start_ms, gap_end_ms = longest
        cut_point_ms = (gap_start_ms + gap_end_ms) / 2
        gap_duration_ms = gap_end_ms - gap_start_ms

        # Confidence scales mildly with gap duration: a 2s silence is more likely
        # a real break than a 400ms one, but we cap it — this is still a guess,
        # never as trustworthy as verified transcript matching.
        confidence = min(0.3 + (gap_duration_ms / 5000), 0.6)

        return CutPointResult(
            method=SourceMethod.SILENCE_DETECTION,
            success=True,
            timestamp=cut_point_ms / 1000.0,
            confidence=confidence,
            reason=(
                f"No transcript source available — fell back to detecting the longest silence "
                f"gap ({gap_duration_ms}ms at {gap_start_ms/1000:.1f}s-{gap_end_ms/1000:.1f}s) "
                f"as a plausible sentence/word boundary. This is unverified against the target "
                f"transcript, hence capped confidence."
            ),
            raw_data={
                "all_silent_ranges_ms": silent_ranges,
                "chosen_gap_ms": [gap_start_ms, gap_end_ms],
                "min_silence_len_ms": self.min_silence_len_ms,
                "silence_thresh_db": self.silence_thresh_db,
            },
        )