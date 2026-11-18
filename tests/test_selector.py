import pytest
from conftest import make_track

from bili_subtitle.errors import SubtitleSelectionError
from bili_subtitle.models import TrackKind, VideoPart
from bili_subtitle.selector import select_subtitle


def test_manual_chinese_subtitle_has_priority(video_part: VideoPart) -> None:
    automatic = make_track(kind=TrackKind.AUTOMATIC)
    manual = make_track(url="https://example.test/manual.json")
    video_part.tracks = [automatic, manual]

    assert select_subtitle(video_part) == manual


def test_platform_automatic_subtitle_is_used_when_manual_is_missing(
    video_part: VideoPart,
) -> None:
    automatic = make_track(kind=TrackKind.AUTOMATIC, language="ai-zh")
    video_part.tracks = [automatic]

    assert select_subtitle(video_part) == automatic


def test_no_subtitle_returns_none_for_asr_fallback(video_part: VideoPart) -> None:
    assert select_subtitle(video_part) is None


def test_requested_language_uses_manual_before_automatic(video_part: VideoPart) -> None:
    automatic = make_track(language="en-US", kind=TrackKind.AUTOMATIC)
    manual = make_track(language="en")
    video_part.tracks = [automatic, manual]

    assert select_subtitle(video_part, "en") == manual


def test_missing_requested_language_does_not_fall_back_to_asr(
    video_part: VideoPart,
) -> None:
    video_part.tracks = [make_track(language="en")]

    with pytest.raises(SubtitleSelectionError) as error:
        select_subtitle(video_part, "zh")

    assert error.value.code == "LANGUAGE_NOT_FOUND"
    assert "en" in str(error.value)


def test_single_non_chinese_track_is_selected(video_part: VideoPart) -> None:
    track = make_track(language="en")
    video_part.tracks = [track]

    assert select_subtitle(video_part) == track


def test_multiple_non_chinese_tracks_require_explicit_language(
    video_part: VideoPart,
) -> None:
    video_part.tracks = [make_track(language="en"), make_track(language="ja")]

    with pytest.raises(SubtitleSelectionError) as error:
        select_subtitle(video_part)

    assert error.value.code == "AMBIGUOUS_SUBTITLE"


def test_chinese_track_is_preferred_across_sources(video_part: VideoPart) -> None:
    english_manual = make_track(language="en")
    chinese_auto = make_track(language="ai-zh", kind=TrackKind.AUTOMATIC)
    video_part.tracks = [english_manual, chinese_auto]

    assert select_subtitle(video_part) == chinese_auto
