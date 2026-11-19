class AppError(Exception):
    """Base error with a stable code and pipeline stage for CLI reporting."""

    default_code = "APP_ERROR"
    default_stage = "unknown"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.stage = stage or self.default_stage


class InputError(AppError):
    default_code = "INVALID_VIDEO_INPUT"
    default_stage = "input"


class CompositionError(AppError):
    default_code = "COMPOSITION_FAILED"
    default_stage = "composition"


class ProgressError(AppError):
    default_code = "PROGRESS_ERROR"
    default_stage = "progress"


class SubtitleSelectionError(AppError):
    default_code = "SUBTITLE_SELECTION_FAILED"
    default_stage = "source_selection"


class SubtitleDownloadError(AppError):
    default_code = "SUBTITLE_DOWNLOAD_FAILED"
    default_stage = "subtitle_download"


class SubtitleParseError(AppError):
    default_code = "SUBTITLE_PARSE_FAILED"
    default_stage = "subtitle_parse"


class ExtractorError(AppError):
    default_code = "EXTRACTOR_FAILED"


class AudioDownloadError(AppError):
    default_code = "AUDIO_DOWNLOAD_FAILED"
    default_stage = "audio_download"


class PreflightError(AppError):
    default_code = "PREFLIGHT_FAILED"
    default_stage = "preflight"


class AudioConversionError(AppError):
    default_code = "FFMPEG_CONVERSION_FAILED"
    default_stage = "audio_conversion"


class AsrError(AppError):
    default_code = "ASR_FAILED"
    default_stage = "transcription"


class OutputExistsError(AppError):
    default_code = "OUTPUT_EXISTS"
    default_stage = "output_check"


class PipelineError(AppError):
    default_code = "PIPELINE_FAILED"
