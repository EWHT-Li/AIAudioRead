from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from pydantic import ValidationError

from bili_subtitle.errors import SubtitleParseError
from bili_subtitle.models import Segment

_TIMESTAMP_RE = re.compile(
    r"(?:(?P<hours>\d+):)?(?P<minutes>\d{2}):(?P<seconds>\d{2})[,.](?P<milliseconds>\d{3})"
)


@dataclass
class ParsedSubtitle:
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _milliseconds(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError("timestamp is not numeric")
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("timestamp is not finite")
        return int((Decimal(str(value)) * 1000).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except (InvalidOperation, TypeError, ValueError, OverflowError) as error:
        raise ValueError("timestamp is not numeric") from error


def _normalize(segments: list[Segment]) -> list[Segment]:
    ordered = sorted(segments, key=lambda segment: segment.start_ms)
    return [segment.model_copy(update={"index": index}) for index, segment in enumerate(ordered, 1)]


def _unusable(warnings: list[str]) -> SubtitleParseError:
    detail = f"：{'; '.join(warnings[:3])}" if warnings else ""
    return SubtitleParseError(f"字幕没有有效内容{detail}", code="SUBTITLE_UNUSABLE")


def _parse_json(content: str) -> ParsedSubtitle:
    try:
        payload = json.loads(content)
        body = payload.get("body") if isinstance(payload, dict) else payload
        if not isinstance(body, list):
            raise ValueError("JSON subtitle does not contain a body list")
    except (json.JSONDecodeError, ValueError) as error:
        raise SubtitleParseError(f"字幕 JSON 解析失败：{error}") from error

    segments: list[Segment] = []
    warnings: list[str] = []
    for cue_index, cue in enumerate(body, 1):
        try:
            if not isinstance(cue, dict):
                raise ValueError("cue is not an object")
            text = str(cue.get("content", "")).strip()
            if not text:
                raise ValueError("blank text")
            start_ms = _milliseconds(cue.get("from"))
            end_ms = _milliseconds(cue.get("to"))
            segments.append(
                Segment(index=len(segments) + 1, start_ms=start_ms, end_ms=end_ms, text=text)
            )
        except (ValueError, ValidationError) as error:
            warnings.append(f"cue {cue_index}: {error}")

    if not segments:
        raise _unusable(warnings)
    return ParsedSubtitle(segments=_normalize(segments), warnings=warnings)


def _timestamp_ms(value: str) -> int:
    match = _TIMESTAMP_RE.search(value.strip())
    if match is None:
        raise ValueError(f"invalid timestamp: {value}")
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid timestamp: {value}")
    return (
        ((hours * 60 + minutes) * 60 + seconds) * 1000
        + int(match.group("milliseconds"))
    )


def _parse_timed_text(content: str) -> ParsedSubtitle:
    segments: list[Segment] = []
    warnings: list[str] = []
    blocks = re.split(r"\r?\n\r?\n", content.replace("\r\n", "\n").strip())

    for cue_index, block in enumerate(blocks, 1):
        lines = block.splitlines()
        timing_index = next((index for index, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            continue
        try:
            timing = lines[timing_index]
            start_text, end_text = timing.split("-->", maxsplit=1)
            start_ms = _timestamp_ms(start_text)
            end_ms = _timestamp_ms(end_text)
            text = "\n".join(lines[timing_index + 1 :]).strip()
            segments.append(
                Segment(index=len(segments) + 1, start_ms=start_ms, end_ms=end_ms, text=text)
            )
        except (ValueError, ValidationError) as error:
            warnings.append(f"cue {cue_index}: {error}")

    if not segments:
        raise _unusable(warnings)
    return ParsedSubtitle(segments=_normalize(segments), warnings=warnings)


def parse_subtitle(data: bytes, extension: str) -> ParsedSubtitle:
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise SubtitleParseError("字幕不是有效的 UTF-8 文本") from error

    stripped = content.lstrip()
    if extension.lower().lstrip(".") == "json" or stripped.startswith(("{", "[")):
        return _parse_json(content)
    return _parse_timed_text(content)
