from abc import ABC, abstractmethod
from src.models import CutPointResult


class CutPointProvider(ABC):
    """Base class every cut-point-finding strategy must implement."""

    name: str

    @abstractmethod
    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        """
        Try to find a cut point. Must NEVER raise — catch everything internally
        and return a CutPointResult(success=False, reason=...) on any failure.
        This is what makes 'no silent failure' structurally enforced rather
        than just a coding convention.
        """
        raise NotImplementedError