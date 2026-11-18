import pytest

from bili_subtitle.models import SubtitleTrack, TrackKind, VideoPart


@pytest.fixture
def video_part() -> VideoPart:
    return VideoPart(
        bvid="BV1ab411c7XY",
        cid="123456",
        page=1,
        title="测试视频",
        duration_ms=12_000,
        requested_url="https://www.bilibili.com/video/BV1ab411c7XY/?p=1",
    )


def make_track(
    language: str = "zh-CN",
    kind: TrackKind = TrackKind.MANUAL,
    url: str | None = None,
    extension: str = "json",
) -> SubtitleTrack:
    return SubtitleTrack(
        language=language,
        kind=kind,
        url=url or f"https://example.test/{kind.value}/{language}.{extension}",
        extension=extension,
    )
