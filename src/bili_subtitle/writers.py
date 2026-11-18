from bili_subtitle.models import Transcript


def format_srt_timestamp(milliseconds: int) -> str:
    if milliseconds < 0:
        raise ValueError("SRT timestamp cannot be negative")
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def transcript_to_srt(transcript: Transcript) -> str:
    cues = []
    for segment in transcript.segments:
        cues.append(
            f"{segment.index}\n"
            f"{format_srt_timestamp(segment.start_ms)} --> "
            f"{format_srt_timestamp(segment.end_ms)}\n"
            f"{segment.text}"
        )
    return "\n\n".join(cues) + ("\n" if cues else "")
