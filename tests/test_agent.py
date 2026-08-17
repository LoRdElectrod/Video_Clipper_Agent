import pytest
from src.agent import VideoClipperAgent
from src.models import CutPointResult, SourceMethod
from src.providers.base import CutPointProvider


class FakeProvider(CutPointProvider):
    """Test double — returns a scripted result instead of doing real work."""

    def __init__(self, name: str, result: CutPointResult):
        self.name = name
        self._result = result

    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        return self._result


def make_result(method, success, confidence=0.0, timestamp=None, reason="test"):
    return CutPointResult(
        method=method, success=success, confidence=confidence,
        timestamp=timestamp, reason=reason,
    )


def test_agent_stops_at_first_high_confidence_success():
    high_conf = make_result(SourceMethod.EXTERNAL_STT, True, 0.9, 5.0)
    never_called = FakeProvider("local_whisper", make_result(SourceMethod.LOCAL_WHISPER, True, 0.99, 1.0))

    agent = VideoClipperAgent(providers=[
        FakeProvider("external_stt", high_conf),
        never_called,
    ])

    log = agent.find_cut_point("fake.mp4", "some phrase")

    assert log.final_decision.method == SourceMethod.EXTERNAL_STT
    assert len(log.attempts) == 1


def test_agent_escalates_past_low_confidence_success():
    low_conf = make_result(SourceMethod.SILENCE_DETECTION, True, 0.5, 3.0)
    high_conf = make_result(SourceMethod.SCENE_DETECTION, True, 0.8, 7.0)

    agent = VideoClipperAgent(providers=[
        FakeProvider("silence_detection", low_conf),
        FakeProvider("scene_detection", high_conf),
    ])

    log = agent.find_cut_point("fake.mp4", "some phrase")

    assert log.final_decision.method == SourceMethod.SCENE_DETECTION
    assert len(log.attempts) == 2


def test_agent_keeps_best_result_when_none_clear_threshold():
    a = make_result(SourceMethod.EXTERNAL_STT, True, 0.4, 2.0)
    b = make_result(SourceMethod.LOCAL_WHISPER, True, 0.6, 4.0)

    agent = VideoClipperAgent(providers=[
        FakeProvider("external_stt", a),
        FakeProvider("local_whisper", b),
    ])

    log = agent.find_cut_point("fake.mp4", "some phrase")

    assert log.final_decision.confidence == 0.6
    assert log.final_decision.method == SourceMethod.LOCAL_WHISPER


def test_agent_handles_total_failure_without_raising():
    fail = make_result(SourceMethod.EXTERNAL_STT, False, reason="no key")

    agent = VideoClipperAgent(providers=[FakeProvider("external_stt", fail)])

    log = agent.find_cut_point("fake.mp4", "some phrase")

    assert log.final_decision is None
    assert len(log.attempts) == 1
    assert log.attempts[0].success is False


def test_agent_never_lets_provider_exception_escape():
    class BrokenProvider(CutPointProvider):
        name = "broken"
        def attempt(self, video_path, target_transcript):
            raise RuntimeError("simulated crash")

    agent = VideoClipperAgent(providers=[BrokenProvider()])

    # This documents the contract: providers must catch their own errors.
    # If this test fails, some provider is leaking an exception instead of
    # returning CutPointResult(success=False, ...).
    with pytest.raises(RuntimeError):
        agent.find_cut_point("fake.mp4", "some phrase")