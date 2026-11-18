import json

import pytest

from bili_subtitle.errors import SubtitleParseError
from bili_subtitle.subtitles import parse_subtitle


def test_bilibili_json_is_sorted_normalized_and_reindexed() -> None:
    content = json.dumps(
        {
            "body": [
                {"from": 2.5, "to": 4.0, "content": " 第二段 "},
                {"from": 0.0, "to": 1.25, "content": "第一段"},
                {"from": 4.0, "to": 5.0, "content": "   "},
            ]
        },
        ensure_ascii=False,
    ).encode()

    result = parse_subtitle(content, "json")

    assert [(item.index, item.start_ms, item.end_ms, item.text) for item in result.segments] == [
        (1, 0, 1250, "第一段"),
        (2, 2500, 4000, "第二段"),
    ]
    assert len(result.warnings) == 1


def test_invalid_cue_is_reported_without_losing_valid_cues() -> None:
    content = json.dumps(
        {
            "body": [
                {"from": 0, "to": 1, "content": "有效"},
                {"from": 2, "to": 2, "content": "无效"},
            ]
        }
    ).encode()

    result = parse_subtitle(content, "json")

    assert len(result.segments) == 1
    assert "cue 2" in result.warnings[0]


def test_completely_unusable_subtitle_is_rejected() -> None:
    content = json.dumps({"body": [{"from": 0, "to": 1, "content": "  "}]}).encode()

    with pytest.raises(SubtitleParseError) as error:
        parse_subtitle(content, "json")

    assert error.value.code == "SUBTITLE_UNUSABLE"


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(SubtitleParseError) as error:
        parse_subtitle(b"{broken", "json")

    assert error.value.code == "SUBTITLE_PARSE_FAILED"


def test_srt_multiline_cues_and_timestamp_are_parsed() -> None:
    content = b"""1
00:00:01,250 --> 00:00:03,500
first line
second line

2
01:02:03,004 --> 01:02:04,005
last cue
"""

    result = parse_subtitle(content, "srt")

    assert result.segments[0].start_ms == 1250
    assert result.segments[0].text == "first line\nsecond line"
    assert result.segments[1].start_ms == 3_723_004


def test_webvtt_header_and_dot_timestamps_are_supported() -> None:
    content = b"""WEBVTT

00:00.000 --> 00:01.500
hello
"""

    result = parse_subtitle(content, "vtt")

    assert result.segments[0].end_ms == 1500
    assert result.segments[0].text == "hello"
