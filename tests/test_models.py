import pytest
from pydantic import ValidationError

from bili_subtitle.errors import InputError
from bili_subtitle.models import Segment, VideoRef


def test_parse_bvid_defaults_to_first_page() -> None:
    ref = VideoRef.parse("BV1ab411c7XY")

    assert ref.bvid == "BV1ab411c7XY"
    assert ref.page == 1
    assert ref.page_was_explicit is False
    assert ref.requested_url == "https://www.bilibili.com/video/BV1ab411c7XY/?p=1"


def test_parse_video_url_preserves_explicit_page() -> None:
    ref = VideoRef.parse(
        "https://www.bilibili.com/video/BV1ab411c7XY/?p=3&spm_id_from=333.999"
    )

    assert ref.page == 3
    assert ref.page_was_explicit is True


def test_explicit_page_can_be_overridden() -> None:
    ref = VideoRef.parse("BV1ab411c7XY").with_page(2)

    assert ref.page == 2
    assert ref.page_was_explicit is True


@pytest.mark.parametrize(
    "value",
    [
        "not-a-video",
        "https://example.com/video/BV1ab411c7XY",
        "https://www.bilibili.com/video/BV1ab411c7XY/?p=0",
        "https://www.bilibili.com/video/BV1ab411c7XY/?p=abc",
    ],
)
def test_invalid_input_is_rejected_before_network(value: str) -> None:
    with pytest.raises(InputError) as error:
        VideoRef.parse(value)

    assert error.value.code == "INVALID_VIDEO_INPUT"


def test_segment_requires_positive_duration() -> None:
    with pytest.raises(ValidationError):
        Segment(index=1, start_ms=1000, end_ms=1000, text="无效")


def test_segment_strips_text() -> None:
    segment = Segment(index=1, start_ms=0, end_ms=1000, text="  有效字幕\n")

    assert segment.text == "有效字幕"
