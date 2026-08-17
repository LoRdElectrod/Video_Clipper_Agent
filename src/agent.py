from src.models import DecisionLog, CutPointResult, SourceMethod
from src.providers.base import CutPointProvider
from src.providers.external_stt import ExternalSTTProvider
from src.providers.local_whisper import LocalWhisperProvider
from src.providers.silence_detection import SilenceDetectionProvider
from src.providers.scene_detection import SceneDetectionProvider

# Confidence at or above this means "good enough, stop escalating."
# Below this, we keep trying lower-confidence fallbacks in case one of
# them somehow beats it (rare, but the agent shouldn't assume the first
# success is automatically the best available answer).
ACCEPT_THRESHOLD = 0.7


class VideoClipperAgent:
    def __init__(self, providers: list[CutPointProvider] | None = None):
        # Default priority order: verified transcript sources first,
        # unverified structural heuristics last.
        self.providers = providers or [
            ExternalSTTProvider(),
            LocalWhisperProvider(),
            SilenceDetectionProvider(),
            SceneDetectionProvider(),
        ]

    def find_cut_point(self, video_path: str, target_transcript: str) -> DecisionLog:
        log = DecisionLog(video_path=video_path, target_transcript=target_transcript)

        best_result: CutPointResult | None = None

        for provider in self.providers:
            result = provider.attempt(video_path, target_transcript)
            log.add_attempt(result)

            if not result.success:
                continue

            if best_result is None or result.confidence > best_result.confidence:
                best_result = result

            if result.confidence >= ACCEPT_THRESHOLD:
                # Good enough — stop escalating through weaker fallbacks
                break

        if best_result is None:
            # Every single provider failed — this is the true worst case.
            # We still return a DecisionLog (never raise), with final_decision
            # left as None, so the caller can decide how to handle total failure.
            log.final_decision = None
        else:
            log.final_decision = best_result

        return log