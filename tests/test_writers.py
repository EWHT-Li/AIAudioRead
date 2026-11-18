from bili_subtitle.models import Segment, SubtitleMetadata, SubtitleSource, Transcript, VideoPart
from bili_subtitle.writers import format_srt_timestamp, transcript_to_srt


def test_srt_timestamp_supports_durations_over_one_hundred_hours() -> None:
    assert format_srt_timestamp(360_000_123) == "100:00:00,123"


def test_transcript_is_written_as_numbered_srt(video_part: VideoPart) -> None:
    transcript = Transcript(
        video=video_part.to_info(),
        subtitle=SubtitleMetadata(
            source=SubtitleSource.BILIBILI_MANUAL,
            language="zh-CN",
            is_auto_generated=False,
        ),
        segments=[
            Segment(index=1, start_ms=0, end_ms=1250, text="第一段"),
            Segment(index=2, start_ms=1250, end_ms=2500, text="第二行\n换行"),
        ],
    )

    assert transcript_to_srt(transcript) == (
        "1\n00:00:00,000 --> 00:00:01,250\n第一段\n\n"
        "2\n00:00:01,250 --> 00:00:02,500\n第二行\n换行\n"
    )
