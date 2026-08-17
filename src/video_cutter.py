import subprocess
import ffmpeg


class VideoCutError(Exception):
    pass


def get_video_duration(video_path: str) -> float:
    try:
        probe = ffmpeg.probe(video_path)
        return float(probe["format"]["duration"])
    except (ffmpeg.Error, KeyError, ValueError) as e:
        raise VideoCutError(f"Could not read video duration: {e}")


def cut_clip(
    video_path: str,
    start_time_s: float,
    output_path: str,
    clip_duration_s: float = 15.0,
) -> str:
    """
    Cuts a clip of clip_duration_s seconds starting at start_time_s.
    Re-encodes (not stream-copy) so the cut lands exactly at start_time_s
    rather than snapping to the nearest keyframe, which matters since our
    whole premise is precise word-boundary cutting.
    """
    total_duration = get_video_duration(video_path)

    if start_time_s < 0 or start_time_s >= total_duration:
        raise VideoCutError(
            f"start_time_s={start_time_s:.2f} is outside video duration ({total_duration:.2f}s)"
        )

    actual_duration = min(clip_duration_s, total_duration - start_time_s)

    try:
        (
            ffmpeg
            .input(video_path, ss=start_time_s)
            .output(output_path, t=actual_duration)
            .overwrite_output()
            .run(quiet=True, capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode() if e.stderr else str(e)
        raise VideoCutError(f"ffmpeg failed to cut clip: {stderr}")

    return output_path