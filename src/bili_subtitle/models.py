from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bili_subtitle.errors import InputError

_BVID_PATTERN = r"BV[0-9A-Za-z]{10}"
_BVID_RE = re.compile(rf"^{_BVID_PATTERN}$")
_VIDEO_PATH_RE = re.compile(rf"^/video/({_BVID_PATTERN})/?$")


class TrackKind(StrEnum):
    MANUAL = "manual"
    AUTOMATIC = "automatic"


class SubtitleSource(StrEnum):
    BILIBILI_MANUAL = "bilibili_manual"
    BILIBILI_AUTO = "bilibili_auto"
    FASTER_WHISPER = "faster_whisper"


class AsrMode(StrEnum):
    AUTO = "auto"
    NEVER = "never"
    ONLY = "only"


class RunStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DISCOVERED = "discovered"
    SOURCE_SELECTED = "source_selected"
    EXTRACTING_SUBTITLE = "extracting_subtitle"
    PREPARING_AUDIO = "preparing_audio"
    TRANSCRIBING = "transcribing"
    EXPORTING = "exporting"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PARTIAL_SUCCESS = "partial_success"
    NO_SPEECH = "no_speech"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class VideoRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    bvid: str
    page: int = Field(default=1, ge=1)
    requested_url: str
    page_was_explicit: bool = False

    @classmethod
    def parse(cls, value: str) -> VideoRef:
        candidate = value.strip()
        if _BVID_RE.fullmatch(candidate):
            return cls._create(candidate, 1, False)

        try:
            parsed = urlsplit(candidate)
            hostname = (parsed.hostname or "").lower()
            path_match = _VIDEO_PATH_RE.fullmatch(parsed.path)
            valid_host = hostname == "bilibili.com" or hostname.endswith(".bilibili.com")
            if parsed.scheme not in {"http", "https"} or not valid_host or not path_match:
                raise InputError(f"不支持的 B 站视频输入：{value}")

            page_values = parse_qs(parsed.query, keep_blank_values=True).get("p", [])
            page_was_explicit = bool(page_values)
            page_text = page_values[0] if page_values else "1"
            if not page_text.isdigit() or int(page_text) < 1:
                raise InputError(f"无效的分 P 页码：{page_text or '(empty)'}")
            return cls._create(path_match.group(1), int(page_text), page_was_explicit)
        except InputError:
            raise
        except (ValueError, UnicodeError) as error:
            raise InputError(f"无法解析视频输入：{value}") from error

    @classmethod
    def _create(cls, bvid: str, page: int, explicit: bool) -> VideoRef:
        return cls(
            bvid=bvid,
            page=page,
            page_was_explicit=explicit,
            requested_url=f"https://www.bilibili.com/video/{bvid}/?p={page}",
        )

    def with_page(self, page: int) -> VideoRef:
        if page < 1:
            raise InputError(f"无效的分 P 页码：{page}")
        return self._create(self.bvid, page, True)


class SubtitleTrack(BaseModel):
    language: str
    kind: TrackKind
    url: str | None = None
    data: str | None = None
    extension: str = "json"
    name: str | None = None

    @model_validator(mode="after")
    def validate_source(self) -> SubtitleTrack:
        if self.url is None and self.data is None:
            raise ValueError("subtitle track requires url or embedded data")
        return self


class VideoInfo(BaseModel):
    bvid: str
    cid: str
    page: int = Field(ge=1)
    title: str
    duration_ms: int = Field(default=0, ge=0)
    requested_url: str


class VideoPart(VideoInfo):
    tracks: list[SubtitleTrack] = Field(default_factory=list)

    def to_info(self) -> VideoInfo:
        return VideoInfo(**self.model_dump(exclude={"tracks"}))


class Video(BaseModel):
    bvid: str
    title: str
    total_pages: int = Field(default=1, ge=1)
    parts: list[VideoPart] = Field(default_factory=list)


class Segment(BaseModel):
    index: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("subtitle text must not be blank")
        return normalized

    @model_validator(mode="after")
    def validate_interval(self) -> Segment:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class SubtitleMetadata(BaseModel):
    source: SubtitleSource
    language: str
    is_auto_generated: bool
    model: str | None = None
    device: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class Transcript(BaseModel):
    schema_version: Literal[1] = 1
    video: VideoInfo
    subtitle: SubtitleMetadata
    segments: list[Segment] = Field(default_factory=list)


class RawSubtitle(BaseModel):
    data: bytes
    extension: str


class AsrConfig(BaseModel):
    model: str = "small"
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"
    beam_size: int = Field(default=5, ge=1)
    vad_filter: bool = True
    word_timestamps: bool = False
    model_cache: Path | None = None


class ExtractionOptions(BaseModel):
    output_dir: Path = Path("output")
    language: str | None = None
    asr_mode: AsrMode = AsrMode.AUTO
    asr: AsrConfig = Field(default_factory=AsrConfig)
    all_pages: bool = False
    concurrency: int = Field(default=1, ge=1, le=8)
    overwrite: bool = False
    keep_temp: bool = False
    cookies_file: Path | None = None
    ffmpeg_path: str = "ffmpeg"


class AsrResult(BaseModel):
    segments: list[Segment] = Field(default_factory=list)
    language: str
    model: str
    device: str
    warnings: list[str] = Field(default_factory=list)


class RunManifest(BaseModel):
    schema_version: Literal[1] = 1
    status: RunStatus
    fingerprint: str
    video: VideoInfo
    source: SubtitleSource | None = None
    created_at: datetime
    run_duration_ms: int = Field(ge=0)
    tool_version: str
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    outputs: dict[str, str] = Field(default_factory=dict)


class PartResult(BaseModel):
    status: RunStatus
    part: VideoPart
    source: SubtitleSource | None = None
    srt_path: Path | None = None
    transcript_path: Path | None = None
    manifest_path: Path | None = None
    error_code: str | None = None
    error_message: str | None = None


class BatchResult(BaseModel):
    results: list[PartResult]
    status: RunStatus = RunStatus.FAILED
    progress_path: Path | None = None

    @model_validator(mode="after")
    def calculate_status(self) -> BatchResult:
        statuses = [item.status for item in self.results]
        if not statuses:
            self.status = RunStatus.FAILED
        elif any(status == RunStatus.CANCELLED for status in statuses):
            self.status = RunStatus.CANCELLED
        elif all(status in {RunStatus.SUCCEEDED, RunStatus.SKIPPED} for status in statuses):
            self.status = RunStatus.SUCCEEDED
        elif all(status in {RunStatus.FAILED, RunStatus.NO_SPEECH} for status in statuses):
            self.status = RunStatus.FAILED
        else:
            self.status = RunStatus.PARTIAL_SUCCESS
        return self

    @property
    def exit_code(self) -> int:
        return 0 if self.status == RunStatus.SUCCEEDED else 1
