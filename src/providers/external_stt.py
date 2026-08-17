import os
import time
import requests
from src.alignment import find_best_matching_window
from src.providers.base import CutPointProvider
from src.models import CutPointResult, SourceMethod

ASSEMBLYAI_BASE = "https://api.assemblyai.com/v2"


class ExternalSTTProvider(CutPointProvider):
    name = "external_stt"

    def attempt(self, video_path: str, target_transcript: str) -> CutPointResult:
        api_key = os.getenv("ASSEMBLYAI_API_KEY")
        if not api_key:
            return CutPointResult(
                method=SourceMethod.EXTERNAL_STT,
                success=False,
                reason="ASSEMBLYAI_API_KEY not set in environment — external STT unavailable",
            )

        headers = {"Authorization": api_key}

        try:
            with open(video_path, "rb") as f:
                upload_resp = requests.post(
                    f"{ASSEMBLYAI_BASE}/upload", headers=headers, data=f, timeout=30
                )
            upload_resp.raise_for_status()
            audio_url = upload_resp.json()["upload_url"]

            transcript_resp = requests.post(
                f"{ASSEMBLYAI_BASE}/transcript",
                headers=headers,
                json={"audio_url": audio_url},
                timeout=30,
            )
            transcript_resp.raise_for_status()
            transcript_id = transcript_resp.json()["id"]

            words = self._poll_until_done(transcript_id, headers)

        except requests.exceptions.RequestException as e:
            return CutPointResult(
                method=SourceMethod.EXTERNAL_STT,
                success=False,
                reason=f"Network/API error calling AssemblyAI: {e}",
            )
        except TimeoutError as e:
            return CutPointResult(
                method=SourceMethod.EXTERNAL_STT,
                success=False,
                reason=str(e),
            )

        if not words:
            return CutPointResult(
                method=SourceMethod.EXTERNAL_STT,
                success=False,
                reason="AssemblyAI returned an empty transcript (silent or unintelligible audio)",
            )

        timestamp, confidence, matched_text = find_best_matching_window(
            words, target_transcript, text_key="text", start_key="start", start_in_ms=True
        )
        
        if timestamp is None:
            return CutPointResult(
                method=SourceMethod.EXTERNAL_STT,
                success=False,
                reason="Transcript received but target phrase not found in it",
            )
            
        return CutPointResult(
            method=SourceMethod.EXTERNAL_STT,
            success=True,
            timestamp=timestamp,
            confidence=confidence,
            reason=f"Matched target phrase to transcript window '{matched_text}' with {confidence:.0%} similarity",
            raw_data={"matched_window": matched_text, "word_count": len(words)},
        )

    def _poll_until_done(self, transcript_id: str, headers: dict, max_wait_s: int = 120):
        elapsed = 0
        interval = 3
        while elapsed < max_wait_s:
            r = requests.get(f"{ASSEMBLYAI_BASE}/transcript/{transcript_id}", headers=headers, timeout=30)
            r.raise_for_status()
            data = r.json()
            status = data["status"]

            if status == "completed":
                return data.get("words", [])
            if status == "error":
                raise TimeoutError(f"AssemblyAI transcription failed: {data.get('error')}")

            time.sleep(interval)
            elapsed += interval

        raise TimeoutError(f"AssemblyAI transcription did not complete within {max_wait_s}s")