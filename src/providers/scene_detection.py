from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from src.providers.base import CutPointProvider
from src.models import CutPointResult, SourceMethod


class SceneDetectionProvider(CutPointProvider):
    name = "scene_detection"

    def __init__(self, threshold: float = 27.0):
        # 27.0 is PySceneDetect's own recommended default for ContentDetector
        self.threshold = threshold

    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        try:
            video = open_video(video_path)
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector(threshold=self.threshold))
            scene_manager.detect_scenes(video)
            scene_list = scene_manager.get_scene_list()
        except Exception as e:
            return CutPointResult(
                method=SourceMethod.SCENE_DETECTION,
                success=False,
                reason=f"Scene detection failed to process video: {e}",
            )

        if not scene_list:
            return CutPointResult(
                method=SourceMethod.SCENE_DETECTION,
                success=False,
                reason=(
                    f"No scene changes detected (threshold={self.threshold}) — video may be a "
                    f"single continuous shot with no visual cut points available"
                ),
            )

        # Pick the scene boundary closest to the middle of the video as a
        # neutral default — with no transcript and no audio signal, there is
        # no principled way to know *where* the target content is, so we
        # pick the most central visual cut as the least-arbitrary guess.
        video_duration_s = video.duration.get_seconds()
        midpoint_s = video_duration_s / 2

        boundaries_s = [scene[0].get_seconds() for scene in scene_list]
        closest_boundary = min(boundaries_s, key=lambda t: abs(t - midpoint_s))

        return CutPointResult(
            method=SourceMethod.SCENE_DETECTION,
            success=True,
            timestamp=closest_boundary,
            confidence=0.25,
            reason=(
                f"No audio-based source was usable — fell back to visual scene-change detection. "
                f"Found {len(scene_list)} scene boundaries; chose the one closest to the video "
                f"midpoint ({closest_boundary:.1f}s) as the least-arbitrary guess, since visual "
                f"cuts have no correlation to spoken word boundaries. This is the lowest-confidence "
                f"fallback in the chain."
            ),
            raw_data={
                "all_scene_boundaries_s": boundaries_s,
                "video_duration_s": video_duration_s,
                "threshold": self.threshold,
            },
        )