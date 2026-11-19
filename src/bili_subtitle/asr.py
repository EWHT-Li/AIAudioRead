from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from bili_subtitle.errors import AppError, AsrError, PreflightError
from bili_subtitle.models import AsrConfig, AsrResult, Segment

ModelFactory = Callable[[AsrConfig], Any]
RuntimeChecker = Callable[[AsrConfig], None]


def cuda_is_available() -> bool:
    """Return whether CTranslate2 can use a CUDA device with float16 support."""
    try:
        ctranslate2 = importlib.import_module("ctranslate2")
        return (
            ctranslate2.get_cuda_device_count() > 0
            and "float16" in ctranslate2.get_supported_compute_types("cuda")
        )
    except Exception:
        return False


class FasterWhisperRecognizer:
    def __init__(
        self,
        config: AsrConfig,
        *,
        model_factory: ModelFactory | None = None,
        runtime_checker: RuntimeChecker | None = None,
    ) -> None:
        self.config = config
        self._model_factory = model_factory or self._create_model
        self._runtime_checker = runtime_checker or self._check_runtime
        self._model: Any = None

    @staticmethod
    def _check_runtime(config: AsrConfig) -> None:
        try:
            importlib.import_module("faster_whisper")
            if config.device == "cuda":
                ctranslate2 = importlib.import_module("ctranslate2")
                if ctranslate2.get_cuda_device_count() < 1:
                    raise PreflightError(
                        "已选择 CUDA，但 CTranslate2 未检测到可用 CUDA 设备；"
                        "请检查 GPU/CUDA/cuDNN 配置，或改用 --device cpu。",
                        code="CUDA_UNAVAILABLE",
                    )
        except AppError:
            raise
        except Exception as error:
            raise PreflightError(
                f"faster-whisper 运行环境不可用：{error}",
                code="ASR_RUNTIME_UNAVAILABLE",
            ) from error

    @staticmethod
    def _create_model(config: AsrConfig) -> Any:
        module = importlib.import_module("faster_whisper")
        kwargs: dict[str, Any] = {}
        if config.model_cache is not None:
            kwargs["download_root"] = str(config.model_cache)
        return module.WhisperModel(
            config.model,
            device=config.device,
            compute_type=config.compute_type,
            **kwargs,
        )

    def preflight(self) -> None:
        self._runtime_checker(self.config)

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                self._model = self._model_factory(self.config)
            except Exception as error:
                raise AsrError(
                    f"ASR 模型加载失败（{self.config.model}）：{error}",
                    code="ASR_MODEL_LOAD_FAILED",
                ) from error
        return self._model

    @staticmethod
    def _milliseconds(value: float) -> int:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("non-finite timestamp")
        return round(numeric * 1000)

    def transcribe(self, audio_path: Path, language: str | None = None) -> AsrResult:
        try:
            model = self._get_model()
            engine_segments, info = model.transcribe(
                str(audio_path),
                language=language,
                beam_size=self.config.beam_size,
                vad_filter=self.config.vad_filter,
                word_timestamps=self.config.word_timestamps,
            )
            segments: list[Segment] = []
            warnings: list[str] = []
            for engine_index, item in enumerate(engine_segments, 1):
                text = str(item.text).strip()
                if not text:
                    continue
                try:
                    segments.append(
                        Segment(
                            index=len(segments) + 1,
                            start_ms=self._milliseconds(item.start),
                            end_ms=self._milliseconds(item.end),
                            text=text,
                        )
                    )
                except (ValueError, ValidationError) as error:
                    warnings.append(f"ASR segment {engine_index}: {error}")
        except AppError:
            raise
        except Exception as error:
            raise AsrError(f"语音转写失败：{error}") from error

        detected_language = getattr(info, "language", None) or language or "unknown"
        return AsrResult(
            segments=segments,
            language=str(detected_language),
            model=self.config.model,
            device=self.config.device,
            warnings=warnings,
        )
