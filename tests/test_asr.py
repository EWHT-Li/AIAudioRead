import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bili_subtitle.asr import FasterWhisperRecognizer
from bili_subtitle.models import AsrConfig


class FakeModel:
    def __init__(self, segments: list[Any]) -> None:
        self.segments = segments
        self.kwargs: dict[str, Any] = {}

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[Any, Any]:
        self.kwargs = kwargs
        return iter(self.segments), SimpleNamespace(language="zh")


def test_preflight_does_not_load_or_download_model() -> None:
    created: list[FakeModel] = []
    checked: list[AsrConfig] = []
    config = AsrConfig()
    recognizer = FasterWhisperRecognizer(
        config,
        model_factory=lambda current: created.append(FakeModel([])),
        runtime_checker=checked.append,
    )

    recognizer.preflight()

    assert checked == [config]
    assert created == []


def test_segments_are_converted_to_milliseconds_and_blank_text_is_skipped() -> None:
    model = FakeModel(
        [
            SimpleNamespace(start=0.0, end=1.25, text=" 第一段 "),
            SimpleNamespace(start=1.25, end=2.0, text="   "),
            SimpleNamespace(start=2.0, end=3.5, text="第二段"),
        ]
    )
    recognizer = FasterWhisperRecognizer(
        AsrConfig(), model_factory=lambda config: model, runtime_checker=lambda config: None
    )

    result = recognizer.transcribe(Path("audio.wav"), language="zh")

    assert [(item.index, item.start_ms, item.end_ms, item.text) for item in result.segments] == [
        (1, 0, 1250, "第一段"),
        (2, 2000, 3500, "第二段"),
    ]
    assert result.language == "zh"
    assert model.kwargs["language"] == "zh"
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["word_timestamps"] is False


def test_invalid_engine_segment_is_reported() -> None:
    model = FakeModel(
        [
            SimpleNamespace(start=2.0, end=2.0, text="无效"),
            SimpleNamespace(start=0.0, end=1.0, text="有效"),
        ]
    )
    recognizer = FasterWhisperRecognizer(
        AsrConfig(), model_factory=lambda config: model, runtime_checker=lambda config: None
    )

    result = recognizer.transcribe(Path("audio.wav"))

    assert len(result.segments) == 1
    assert len(result.warnings) == 1


def test_installed_pyav_can_decode_faster_whisper_audio(tmp_path: Path) -> None:
    from faster_whisper.audio import decode_audio

    audio_path = tmp_path / "silence.wav"
    with wave.open(str(audio_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 1600)

    audio = decode_audio(str(audio_path), sampling_rate=16000)

    assert audio.shape == (1600,)


def test_no_valid_speech_returns_empty_result() -> None:
    recognizer = FasterWhisperRecognizer(
        AsrConfig(),
        model_factory=lambda config: FakeModel([]),
        runtime_checker=lambda config: None,
    )

    result = recognizer.transcribe(Path("audio.wav"))

    assert result.segments == []
