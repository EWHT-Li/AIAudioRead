from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from bili_subtitle.errors import CompositionError, OutputExistsError
from bili_subtitle.models import Segment, SubtitleSource, Transcript

_ASCII_WORD_END_RE = re.compile(r"[A-Za-z0-9]$")
_ASCII_WORD_START_RE = re.compile(r"^[A-Za-z0-9]")
_NO_SPACE_PREFIX_RE = re.compile(r"^[\s,.;:!?%…，。！？；：、)\]\}】》」』]")


@dataclass(frozen=True)
class Paragraph:
    start_ms: int
    end_ms: int
    text: str


def join_subtitle_text(texts: list[str], language: str) -> str:
    normalized = [" ".join(text.split()) for text in texts if text.strip()]
    result = ""
    for text in normalized:
        if not result:
            result = text
            continue
        needs_space = True
        if _NO_SPACE_PREFIX_RE.match(text) or result.endswith(("(", "[", "{", "（", "【")):
            needs_space = False
        elif language.casefold().startswith("zh") or language.casefold().endswith("-zh"):
            needs_space = bool(
                _ASCII_WORD_END_RE.search(result) and _ASCII_WORD_START_RE.match(text)
            )
        result += (" " if needs_space else "") + text
    return result


def build_paragraphs(
    segments: list[Segment],
    language: str,
    *,
    paragraph_seconds: int = 30,
    max_gap_ms: int = 2000,
) -> list[Paragraph]:
    if paragraph_seconds < 1:
        raise ValueError("paragraph_seconds must be positive")
    if max_gap_ms < 0:
        raise ValueError("max_gap_ms cannot be negative")

    target_ms = paragraph_seconds * 1000
    paragraphs: list[Paragraph] = []
    current: list[Segment] = []

    def flush() -> None:
        if current:
            paragraphs.append(
                Paragraph(
                    start_ms=current[0].start_ms,
                    end_ms=current[-1].end_ms,
                    text=join_subtitle_text([segment.text for segment in current], language),
                )
            )

    for segment in sorted(segments, key=lambda item: item.start_ms):
        if current:
            gap_ms = segment.start_ms - current[-1].end_ms
            exceeds_target = segment.end_ms - current[0].start_ms > target_ms
            if gap_ms > max_gap_ms or exceeds_target:
                flush()
                current = []
        current.append(segment)
    flush()
    return paragraphs


def _format_clock(milliseconds: int, *, include_milliseconds: bool = False) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    suffix = f".{millis:03d}" if include_milliseconds else ""
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{suffix}"


def _single_line(value: str) -> str:
    return " ".join(value.split())


def compose_markdown(
    transcript: Transcript,
    *,
    paragraph_seconds: int = 30,
    include_timestamps: bool = False,
) -> str:
    video = transcript.video
    subtitle = transcript.subtitle
    source_labels = {
        SubtitleSource.BILIBILI_MANUAL: "B 站人工字幕",
        SubtitleSource.BILIBILI_AUTO: "B 站平台自动字幕",
        SubtitleSource.FASTER_WHISPER: "faster-whisper 本地语音识别",
    }
    title = _single_line(video.title) or video.bvid
    lines = [
        f"# {title}",
        "",
        "## 视频信息",
        "",
        f"- **BV 号**：`{video.bvid}`",
        f"- **分 P**：第 {video.page} 分 P（CID：`{video.cid}`）",
        f"- **视频时长**：{_format_clock(video.duration_ms, include_milliseconds=True)}",
        f"- **字幕来源**：{source_labels[subtitle.source]}（`{subtitle.source.value}`）",
        f"- **字幕语言**：{subtitle.language}",
        f"- **字幕段数**：{len(transcript.segments)}",
        f"- **原视频**：<{video.requested_url}>",
    ]
    if subtitle.model is not None:
        lines.append(f"- **识别模型**：{subtitle.model} / {subtitle.device or 'unknown'}")

    paragraphs = build_paragraphs(
        transcript.segments,
        subtitle.language,
        paragraph_seconds=paragraph_seconds,
    )
    lines.extend(["", "## 正文", ""])
    if not paragraphs:
        lines.append("（无有效字幕内容）")
    for paragraph in paragraphs:
        text = paragraph.text
        if include_timestamps:
            start = _format_clock(paragraph.start_ms)
            end = _format_clock(paragraph.end_ms)
            text = f"**[{start} – {end}]** {text}"
        lines.extend([text, ""])

    if subtitle.source == SubtitleSource.FASTER_WHISPER:
        note = (
            "本文由 faster-whisper 自动识别并聚合，仅进行分段合并，未做语义润色，请结合原视频校对。"
        )
    else:
        note = "本文根据视频已有字幕聚合，仅进行分段合并，未做语义润色。"
    lines.extend(["---", "", f"> {note}", ""])
    return "\n".join(lines)


def compose_file(
    input_path: Path,
    output_path: Path | None = None,
    *,
    paragraph_seconds: int = 30,
    include_timestamps: bool = False,
    overwrite: bool = False,
) -> Path:
    input_path = Path(input_path)
    destination = (
        Path(output_path)
        if output_path is not None
        else input_path.with_name(f"{input_path.stem}.transcript.md")
    )
    if input_path.resolve() == destination.resolve():
        raise CompositionError("输出文件不能覆盖输入 JSON", code="OUTPUT_MATCHES_INPUT")

    try:
        content = input_path.read_bytes()
    except OSError as error:
        raise CompositionError(
            f"无法读取结果 JSON：{input_path}；{error}",
            code="TRANSCRIPT_READ_FAILED",
        ) from error
    try:
        transcript = Transcript.model_validate_json(content)
    except (ValidationError, ValueError) as error:
        raise CompositionError(
            f"结果 JSON 格式无效：{input_path}；{error}",
            code="TRANSCRIPT_JSON_INVALID",
        ) from error

    if destination.exists() and not overwrite:
        raise OutputExistsError(f"文字稿已存在：{destination}；需要覆盖时请使用 --overwrite")
    try:
        markdown = compose_markdown(
            transcript,
            paragraph_seconds=paragraph_seconds,
            include_timestamps=include_timestamps,
        )
    except ValueError as error:
        raise CompositionError(f"文字稿段落参数无效：{error}", code="INVALID_PARAGRAPH") from error

    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as temporary_file:
            temporary_file.write(markdown)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination
