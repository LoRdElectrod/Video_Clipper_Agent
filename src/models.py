from __future__ import annotations
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class SourceMethod(str, Enum):
    EXTERNAL_STT = "external_stt"
    LOCAL_WHISPER = "local_whisper"
    SILENCE_DETECTION = "silence_detection"
    SCENE_DETECTION = "scene_detection"


class CutPointResult(BaseModel):
    """Standard result every CutPointProvider must return, success or failure."""
    method: SourceMethod
    success: bool
    timestamp: float | None = None      # seconds into video; None if failed
    confidence: float = 0.0             # 0.0 - 1.0
    reason: str                         # human-readable explanation, always required
    raw_data: dict = Field(default_factory=dict)  # method-specific debug info
    attempted_at: datetime = Field(default_factory=datetime.utcnow)


class DecisionLog(BaseModel):
    """Full record of everything the agent tried, plus its final choice."""
    video_path: str
    target_transcript: str
    attempts: list[CutPointResult] = Field(default_factory=list)
    final_decision: CutPointResult | None = None

    def add_attempt(self, result: CutPointResult) -> None:
        self.attempts.append(result)

    def to_json_file(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=2, exclude_none=False))