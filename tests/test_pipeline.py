import json
from pathlib import Path
from typing import Any

import pytest

from bili_subtitle.errors import SubtitleDownloadError
from bili_subtitle.models import (
    AsrResult,
    ExtractionOptions,
    RawSubtitle,
    RunStatus,
    Segment,
    SubtitleSource,
    Video,
    VideoPart,
    VideoRef,
)
from bili_subtitle.pipeline import ExtractionPipeline
from bili_subtitle.storage import ResultStore
from conftest import make_track


RAW_SUBTITLE = json.dumps(
    {"body": [{"from": 0, "to": 1.5, "content": "原字幕"}]}, ensure_ascii=False
).encode()


class FakeExtractor:
    def __init__(self, parts: list[VideoPart], subtitle: bytes = RAW_SUBTITLE) -> None:
        self.parts = parts
        self.subtitle = subtitle
        self.subtitle_calls = 0
        self.audio_calls = 0
        self.audio_directories: list[Path] = []
        self.subtitle_error: Exception | None = None

    def fetch_metadata(self, ref: VideoRef, all_pages: bool = False) -> Video:
        return Video(bvid=ref.bvid, title="测试视频", parts=self.parts)

    def download_subtitle(self, track: Any) -> RawSubtitle:
        self.subtitle_calls += 1
        if self.subtitle_error:
            raise self.subtitle_error
        return RawSubtitle(data=self.subtitle, extension="json")

    def download_audio(self, part: VideoPart, destination: Path) -> Path:
        self.audio_calls += 1
        self.audio_directories.append(destination)
        audio = destination / "audio.m4a"
        audio.write_bytes(b"audio")
        return audio


class FakeConverter:
    def __init__(self) -> None:
        self.preflight_calls = 0
        self.convert_calls = 0

    def preflight(self) -> None:
        self.preflight_calls += 1

    def convert(self, source: Path, target: Path) -> Path:
        self.convert_calls += 1
        target.write_bytes(b"wav")
        return target


class FakeRecognizer:
    def __init__(self, segments: list[Segment] | None = None) -> None:
        self.preflight_calls = 0
        self.transcribe_calls = 0
        self.segments = segments if segments is not None else [
            Segment(index=1, start_ms=0, end_ms=1500, text="识别字幕")
        ]

    def preflight(self) -> None:
        self.preflight_calls += 1

    def transcribe(self, audio_path: Path, language: str | None = None) -> AsrResult:
        self.transcribe_calls += 1
        return AsrResult(
            segments=self.segments,
            language=language or "zh",
            model="small",
            device="cpu",
        )


def make_pipeline(
    tmp_path: Path,
    parts: list[VideoPart],
    *,
    subtitle: bytes = RAW_SUBTITLE,
    recognizer: FakeRecognizer | None = None,
) -> tuple[ExtractionPipeline, FakeExtractor, FakeConverter, FakeRecognizer]:
    extractor = FakeExtractor(parts, subtitle)
    converter = FakeConverter()
    recognizer = recognizer or FakeRecognizer()
    pipeline = ExtractionPipeline(
        extractor=extractor,
        converter=converter,
        recognizer=recognizer,
        store=ResultStore(tmp_path),
    )
    return pipeline, extractor, converter, recognizer


def options(tmp_path: Path, **values: Any) -> ExtractionOptions:
    return ExtractionOptions(output_dir=tmp_path, **values)


def test_existing_subtitle_never_invokes_asr(tmp_path: Path, video_part: VideoPart) -> None:
    video_part.tracks = [make_track()]
    pipeline, extractor, converter, recognizer = make_pipeline(tmp_path, [video_part])

    result = pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    assert result.results[0].status == RunStatus.SUCCEEDED
    assert result.results[0].source == SubtitleSource.BILIBILI_MANUAL
    assert extractor.subtitle_calls == 1
    assert extractor.audio_calls == 0
    assert converter.preflight_calls == 0
    assert recognizer.transcribe_calls == 0


def test_missing_subtitle_runs_audio_pipeline_once(
    tmp_path: Path, video_part: VideoPart
) -> None:
    pipeline, extractor, converter, recognizer = make_pipeline(tmp_path, [video_part])

    result = pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    assert result.results[0].source == SubtitleSource.FASTER_WHISPER
    assert extractor.audio_calls == 1
    assert converter.preflight_calls == 1
    assert converter.convert_calls == 1
    assert recognizer.preflight_calls == 1
    assert recognizer.transcribe_calls == 1
    assert not extractor.audio_directories[0].exists()


def test_never_mode_rejects_missing_subtitle(tmp_path: Path, video_part: VideoPart) -> None:
    pipeline, extractor, _, recognizer = make_pipeline(tmp_path, [video_part])

    from bili_subtitle.models import AsrMode

    result = pipeline.extract(
        VideoRef.parse(video_part.bvid), options(tmp_path, asr_mode=AsrMode.NEVER)
    )

    assert result.results[0].status == RunStatus.FAILED
    assert result.results[0].error_code == "NO_SUBTITLE"
    assert recognizer.transcribe_calls == 0
    assert extractor.audio_calls == 0


def test_only_mode_forces_asr_even_when_subtitle_exists(
    tmp_path: Path, video_part: VideoPart
) -> None:
    from bili_subtitle.models import AsrMode

    video_part.tracks = [make_track()]
    pipeline, extractor, _, recognizer = make_pipeline(tmp_path, [video_part])

    result = pipeline.extract(
        VideoRef.parse(video_part.bvid), options(tmp_path, asr_mode=AsrMode.ONLY)
    )

    assert result.results[0].source == SubtitleSource.FASTER_WHISPER
    assert extractor.subtitle_calls == 0
    assert recognizer.transcribe_calls == 1


def test_subtitle_network_failure_does_not_trigger_asr(
    tmp_path: Path, video_part: VideoPart
) -> None:
    video_part.tracks = [make_track()]
    pipeline, extractor, _, recognizer = make_pipeline(tmp_path, [video_part])
    extractor.subtitle_error = SubtitleDownloadError("offline")

    result = pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    assert result.results[0].status == RunStatus.FAILED
    assert result.results[0].error_code == "SUBTITLE_DOWNLOAD_FAILED"
    assert recognizer.transcribe_calls == 0


def test_unusable_subtitle_falls_back_to_asr_with_warning(
    tmp_path: Path, video_part: VideoPart
) -> None:
    video_part.tracks = [make_track()]
    pipeline, _, _, recognizer = make_pipeline(
        tmp_path, [video_part], subtitle=b'{"body": [{"from": 0, "to": 1, "content": " "}]}'
    )

    result = pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    assert result.results[0].source == SubtitleSource.FASTER_WHISPER
    assert recognizer.transcribe_calls == 1
    manifest = json.loads(result.results[0].manifest_path.read_text(encoding="utf-8"))
    assert manifest["warnings"]


def test_multi_page_failure_is_isolated(tmp_path: Path, video_part: VideoPart) -> None:
    second = video_part.model_copy(
        update={
            "page": 2,
            "cid": "222",
            "title": "第二集",
            "requested_url": "https://www.bilibili.com/video/BV1ab411c7XY/?p=2",
            "tracks": [make_track()],
        }
    )
    video_part.tracks = []
    pipeline, _, _, _ = make_pipeline(tmp_path, [video_part, second])
    assert pipeline.extractor.subtitle_error is None

    def fail_second_subtitle(track: Any) -> RawSubtitle:
        raise SubtitleDownloadError("offline")

    pipeline.extractor.download_subtitle = fail_second_subtitle  # type: ignore[method-assign]

    result = pipeline.extract(
        VideoRef.parse(video_part.bvid), options(tmp_path, all_pages=True)
    )

    assert [item.status for item in result.results] == [RunStatus.SUCCEEDED, RunStatus.FAILED]
    assert result.status == RunStatus.PARTIAL_SUCCESS
    assert result.exit_code == 1
    assert (tmp_path / video_part.bvid / "p001.srt").exists()


def test_matching_result_is_skipped_on_rerun(tmp_path: Path, video_part: VideoPart) -> None:
    video_part.tracks = [make_track()]
    pipeline, extractor, _, _ = make_pipeline(tmp_path, [video_part])
    ref = VideoRef.parse(video_part.bvid)
    config = options(tmp_path)
    pipeline.extract(ref, config)

    result = pipeline.extract(ref, config)

    assert result.results[0].status == RunStatus.SKIPPED
    assert extractor.subtitle_calls == 1


def test_no_speech_does_not_create_success_srt(tmp_path: Path, video_part: VideoPart) -> None:
    recognizer = FakeRecognizer(segments=[])
    pipeline, _, _, _ = make_pipeline(tmp_path, [video_part], recognizer=recognizer)

    result = pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    assert result.results[0].status == RunStatus.NO_SPEECH
    assert not (tmp_path / video_part.bvid / "p001.srt").exists()
    manifest = json.loads(result.results[0].manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "no_speech"


def test_changed_parameters_require_overwrite(tmp_path: Path, video_part: VideoPart) -> None:
    video_part.tracks = [make_track()]
    pipeline, extractor, _, _ = make_pipeline(tmp_path, [video_part])
    ref = VideoRef.parse(video_part.bvid)
    pipeline.extract(ref, options(tmp_path))

    result = pipeline.extract(ref, options(tmp_path, language="en"))

    assert result.results[0].status == RunStatus.FAILED
    assert result.results[0].error_code == "OUTPUT_EXISTS"
    assert extractor.subtitle_calls == 1
