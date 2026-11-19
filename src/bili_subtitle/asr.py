from __future__ import annotations

import ctypes
import importlib
import math
import os
import sysconfig
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from bili_subtitle.errors import AppError, AsrError, PreflightError
from bili_subtitle.models import AsrConfig, AsrResult, Segment

ModelFactory = Callable[[AsrConfig], Any]
RuntimeChecker = Callable[[AsrConfig], None]


_DLL_DIRECTORY_HANDLES: list[object] = []
_REGISTERED_DLL_DIRECTORIES: set[str] = set()


def _register_cuda_dll_directories() -> None:
    if os.name != "nt":
        return
    nvidia_dir = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    for bin_dir in nvidia_dir.glob("*/bin"):
        if not bin_dir.is_dir():
            continue
        directory = str(bin_dir)
        if directory in _REGISTERED_DLL_DIRECTORIES:
            continue
        _REGISTERED_DLL_DIRECTORIES.add(directory)
        try:
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory))
        except OSError:
            pass
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if directory not in path_entries:
            os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")


def _cuda_library_names() -> tuple[str, str]:
    if os.name == "nt":
        return "cublas64_12.dll", "cudnn_ops64_9.dll"
    return "libcublas.so.12", "libcudnn_ops.so.9"


def _load_cuda_library(name: str) -> bool:
    try:
        ctypes.CDLL(name)
        return True
    except OSError:
        return False


def cuda_is_available() -> bool:
    """Return whether CUDA, float16, and required native libraries are usable."""
    _register_cuda_dll_directories()
    try:
        ctranslate2 = importlib.import_module("ctranslate2")
        if (
            ctranslate2.get_cuda_device_count() < 1
            or "float16" not in ctranslate2.get_supported_compute_types("cuda")
        ):
            return False
        return all(_load_cuda_library(name) for name in _cuda_library_names())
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
                _register_cuda_dll_directories()
                ctranslate2 = importlib.import_module("ctranslate2")
                if ctranslate2.get_cuda_device_count() < 1:
                    raise PreflightError(
                        "已选择 CUDA，但 CTranslate2 未检测到可用 CUDA 设备；"
                        "请检查 GPU/CUDA/cuDNN 配置，或改用 --device cpu。",
                        code="CUDA_UNAVAILABLE",
                    )
                missing = [name for name in _cuda_library_names() if not _load_cuda_library(name)]
                if missing:
                    raise PreflightError(
                        f"CUDA 运行库缺失：{', '.join(missing)}。"
                        "可执行 uv sync --extra cuda 安装项目 CUDA 依赖，或改用 --device cpu。",
                        code="CUDA_LIBRARIES_MISSING",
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
