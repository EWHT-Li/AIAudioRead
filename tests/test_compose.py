import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bili_subtitle.cli import app
from bili_subtitle.compose import (
    build_paragraphs,
    compose_file,
    compose_markdown,
    join_subtitle_text,
)
from bili_subtitle.errors import CompositionError, OutputExistsError
from bili_subtitle.models import (
    Segment,
    SubtitleMetadata,
    SubtitleSource,
    Transcript,
    VideoPart,
)

runner = CliRunner()


def make_transcript(part: VideoPart) -> Transcript:
    return Transcript(
        video=part.to_info(),
        subtitle=SubtitleMetadata(
            source=SubtitleSource.FASTER_WHISPER,
            language="en",
            is_auto_generated=True,
            model="small",
            device="cpu",
            parameters={"compute_type": "int8"},
        ),
        segments=[
            Segment(index=1, start_ms=0, end_ms=10_000, text="Welcome to"),
            Segment(index=2, start_ms=10_000, end_ms=20_000, text="agentic AI."),
            Segment(index=3, start_ms=20_000, end_ms=30_000, text="A new section"),
            Segment(index=4, start_ms=30_000, end_ms=40_000, text="starts here."),
        ],
    )


def test_segments_are_joined_into_time_based_paragraphs(video_part: VideoPart) -> None:
    transcript = make_transcript(video_part)

    paragraphs = build_paragraphs(transcript.segments, "en", paragraph_seconds=20)

    assert len(paragraphs) == 2
    assert paragraphs[0].text == "Welcome to agentic AI."
    assert paragraphs[0].start_ms == 0
    assert paragraphs[0].end_ms == 20_000
    assert paragraphs[1].text == "A new section starts here."


def test_large_silence_gap_forces_a_new_paragraph() -> None:
    segments = [
        Segment(index=1, start_ms=0, end_ms=1000, text="first"),
        Segment(index=2, start_ms=5000, end_ms=6000, text="second"),
    ]

    paragraphs = build_paragraphs(segments, "en", paragraph_seconds=60, max_gap_ms=2000)

    assert [paragraph.text for paragraph in paragraphs] == ["first", "second"]


def test_language_aware_text_joining() -> None:
    assert join_subtitle_text(["Hello", "world", "!"], "en") == "Hello world!"
    assert join_subtitle_text(["你好", "世界"], "zh") == "你好世界"
    assert join_subtitle_text(["Agentic", "AI"], "zh") == "Agentic AI"


def test_markdown_aggregates_metadata_and_body(video_part: VideoPart) -> None:
    transcript = make_transcript(video_part)

    markdown = compose_markdown(transcript, paragraph_seconds=20)

    assert markdown.startswith("# 测试视频\n")
    assert "BV1ab411c7XY" in markdown
    assert "第 1 分 P" in markdown
    assert "00:00:12.000" in markdown
    assert "faster-whisper" in markdown
    assert "small / cpu" in markdown
    assert "**字幕段数**：4" in markdown
    assert "Welcome to agentic AI." in markdown
    assert "A new section starts here." in markdown
    assert "未做语义润色" in markdown
    assert "[00:00:00]" not in markdown


def test_optional_paragraph_timestamps(video_part: VideoPart) -> None:
    markdown = compose_markdown(make_transcript(video_part), include_timestamps=True)

    assert "[00:00:00" in markdown


def test_compose_file_writes_next_to_json_and_protects_output(
    tmp_path: Path, video_part: VideoPart
) -> None:
    input_path = tmp_path / "p001.json"
    input_path.write_text(
        json.dumps(make_transcript(video_part).model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )

    output_path = compose_file(input_path)

    assert output_path == tmp_path / "p001.transcript.md"
    assert output_path.read_text(encoding="utf-8").startswith("# 测试视频")
    with pytest.raises(OutputExistsError):
        compose_file(input_path)

    compose_file(input_path, overwrite=True)


def test_invalid_result_json_has_a_specific_error(tmp_path: Path) -> None:
    input_path = tmp_path / "broken.json"
    input_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(CompositionError) as error:
        compose_file(input_path)

    assert error.value.code == "TRANSCRIPT_JSON_INVALID"


def test_compose_cli_generates_markdown(tmp_path: Path, video_part: VideoPart) -> None:
    input_path = tmp_path / "p001.json"
    input_path.write_text(make_transcript(video_part).model_dump_json(), encoding="utf-8")
    output_path = tmp_path / "article.md"

    result = runner.invoke(
        app,
        ["compose", str(input_path), "--output", str(output_path), "--timestamps"],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    assert "[00:00:00" in output_path.read_text(encoding="utf-8")
