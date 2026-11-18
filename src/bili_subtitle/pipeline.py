from __future__ import annotations

import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from bili_subtitle.errors import (
    AppError,
    OutputExistsError,
    PipelineError,
    SubtitleDownloadError,
    SubtitleParseError,
)
from bili_subtitle.models import (
    AsrResult,
    BatchResult,
    ExtractionOptions,
    PartResult,
    RawSubtitle,
    RunStatus,
    SubtitleMetadata,
    SubtitleSource,
    SubtitleTrack,
    TrackKind,
    Transcript,
    Video,
    VideoPart,
    VideoRef,
)
from bili_subtitle.selector import select_subtitle
from bili_subtitle.storage import ResultStore, StoredOutput
from bili_subtitle.subtitles import parse_subtitle

logger = logging.getLogger(__name__)


class Extractor(Protocol):
    def fetch_metadata(self, ref: VideoRef, all_pages: bool = False) -> Video: ...

    def download_subtitle(self, track: SubtitleTrack) -> RawSubtitle: ...

    def download_audio(self, part: VideoPart, destination: Path) -> Path: ...


class Converter(Protocol):
    def preflight(self) -> None: ...

    def convert(self, source: Path, target: Path) -> Path: ...


class Recognizer(Protocol):
    def preflight(self) -> None: ...

    def transcribe(self, audio_path: Path, language: str | None = None) -> AsrResult: ...


class Reporter(Protocol):
    def stage(self, part: VideoPart, status: RunStatus, message: str) -> None: ...


class NullReporter:
    def stage(self, part: VideoPart, status: RunStatus, message: str) -> None:
        return None


class ExtractionPipeline:
    def __init__(
        self,
        *,
        extractor: Extractor,
        converter: Converter,
        recognizer: Recognizer,
        store: ResultStore,
        reporter: Reporter | None = None,
    ) -> None:
        self.extractor = extractor
        self.converter = converter
        self.recognizer = recognizer
        self.store = store
        self.reporter = reporter or NullReporter()

    def extract(self, ref: VideoRef, options: ExtractionOptions) -> BatchResult:
        video = self.extractor.fetch_metadata(ref, all_pages=options.all_pages)
        if options.all_pages:
            parts = video.parts
        else:
            parts = [part for part in video.parts if part.page == ref.page]
        if not parts:
            raise PipelineError(
                f"没有找到第 {ref.page} 分 P",
                code="PAGE_NOT_FOUND",
                stage="metadata",
            )
        return BatchResult(results=[self._extract_part(part, options) for part in parts])

    def _extract_part(self, part: VideoPart, options: ExtractionOptions) -> PartResult:
        started_at = datetime.now(UTC)
        warnings: list[str] = []
        try:
            reusable = self.store.find_reusable(part, options)
            if reusable is not None:
                return PartResult(
                    status=RunStatus.SKIPPED,
                    part=part,
                    srt_path=reusable.srt_path,
                    transcript_path=reusable.transcript_path,
                    manifest_path=reusable.manifest_path,
                )
            self.store.guard_outputs(part, options)

            if options.asr_mode.value != "only":
                track = select_subtitle(part, options.language)
                if track is not None:
                    try:
                        return self._extract_subtitle(part, track, options, warnings, started_at)
                    except SubtitleParseError as error:
                        if options.asr_mode.value == "never":
                            raise
                        warnings.append(str(error))
                elif options.asr_mode.value == "never":
                    raise PipelineError(
                        "没有可用字幕，且已通过 --asr-mode never 禁止 ASR",
                        code="NO_SUBTITLE",
                        stage="source_selection",
                    )

            return self._transcribe(part, options, warnings, started_at)
        except KeyboardInterrupt:
            self.store.record_failure(
                part,
                options,
                RunStatus.CANCELLED,
                "CANCELLED",
                "用户取消",
                warnings=warnings,
                started_at=started_at,
            )
            raise
        except AppError as error:
            status = RunStatus.NO_SPEECH if error.code == "NO_SPEECH" else RunStatus.FAILED
            manifest_path: Path | None
            if isinstance(error, OutputExistsError):
                manifest_path = self.store.paths(part).manifest_path
                if not manifest_path.exists():
                    manifest_path = None
            else:
                manifest_path = self.store.record_failure(
                    part,
                    options,
                    status,
                    error.code,
                    error.message,
                    warnings=warnings,
                    started_at=started_at,
                )
            return PartResult(
                status=status,
                part=part,
                manifest_path=manifest_path,
                error_code=error.code,
                error_message=error.message,
            )
        except Exception as error:
            logger.exception("Unexpected extraction failure")
            manifest_path = self.store.record_failure(
                part,
                options,
                RunStatus.FAILED,
                "UNEXPECTED_ERROR",
                str(error),
                warnings=warnings,
                started_at=started_at,
            )
            return PartResult(
                status=RunStatus.FAILED,
                part=part,
                manifest_path=manifest_path,
                error_code="UNEXPECTED_ERROR",
                error_message=str(error),
            )

    def _extract_subtitle(
        self,
        part: VideoPart,
        track: SubtitleTrack,
        options: ExtractionOptions,
        warnings: list[str],
        started_at: datetime,
    ) -> PartResult:
        self.reporter.stage(part, RunStatus.EXTRACTING_SUBTITLE, "下载已有字幕")
        try:
            raw = self.extractor.download_subtitle(track)
        except SubtitleDownloadError:
            raise
        parsed = parse_subtitle(raw.data, raw.extension)
        all_warnings = warnings + parsed.warnings
        source = (
            SubtitleSource.BILIBILI_MANUAL
            if track.kind == TrackKind.MANUAL
            else SubtitleSource.BILIBILI_AUTO
        )
        transcript = Transcript(
            video=part.to_info(),
            subtitle=SubtitleMetadata(
                source=source,
                language=track.language,
                is_auto_generated=track.kind == TrackKind.AUTOMATIC,
            ),
            segments=parsed.segments,
        )
        return self._save(part, transcript, options, raw, all_warnings, started_at)

    def _transcribe(
        self,
        part: VideoPart,
        options: ExtractionOptions,
        warnings: list[str],
        started_at: datetime,
    ) -> PartResult:
        self.reporter.stage(part, RunStatus.PREPARING_AUDIO, "检查 ASR 环境并准备音轨")
        self.converter.preflight()
        self.recognizer.preflight()
        work_dir = Path(tempfile.mkdtemp(prefix=f"bili-{part.bvid}-p{part.page}-"))
        try:
            audio_path = self.extractor.download_audio(part, work_dir)
            wav_path = self.converter.convert(audio_path, work_dir / "audio.wav")
            self.reporter.stage(part, RunStatus.TRANSCRIBING, "正在使用本地 ASR 转写")
            result: AsrResult = self.recognizer.transcribe(wav_path, options.language)
            if not result.segments:
                raise PipelineError(
                    "ASR 未识别到有效语音",
                    code="NO_SPEECH",
                    stage="transcription",
                )
            if options.keep_temp:
                warnings.append(f"临时文件已保留：{work_dir}")
            transcript = Transcript(
                video=part.to_info(),
                subtitle=SubtitleMetadata(
                    source=SubtitleSource.FASTER_WHISPER,
                    language=result.language,
                    is_auto_generated=True,
                    model=result.model,
                    device=result.device,
                    parameters=options.asr.model_dump(mode="json", exclude={"model_cache"}),
                ),
                segments=result.segments,
            )
            return self._save(
                part,
                transcript,
                options,
                None,
                warnings + result.warnings,
                started_at,
            )
        finally:
            if not options.keep_temp:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _save(
        self,
        part: VideoPart,
        transcript: Transcript,
        options: ExtractionOptions,
        raw: RawSubtitle | None,
        warnings: list[str],
        started_at: datetime,
    ) -> PartResult:
        self.reporter.stage(part, RunStatus.EXPORTING, "写入 SRT 和 JSON")
        saved: StoredOutput = self.store.save_success(
            part,
            transcript,
            options,
            raw=raw,
            warnings=warnings,
            started_at=started_at,
        )
        return PartResult(
            status=RunStatus.SUCCEEDED,
            part=part,
            source=transcript.subtitle.source,
            srt_path=saved.srt_path,
            transcript_path=saved.transcript_path,
            manifest_path=saved.manifest_path,
        )
