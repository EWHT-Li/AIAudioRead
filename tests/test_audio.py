import subprocess
from pathlib import Path

import pytest

from bili_subtitle.audio import FFmpegConverter
from bili_subtitle.errors import AudioConversionError, PreflightError


def test_missing_ffmpeg_fails_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bili_subtitle.audio.shutil.which", lambda executable: None)

    with pytest.raises(PreflightError) as error:
        FFmpegConverter().preflight()

    assert error.value.code == "FFMPEG_NOT_FOUND"


def test_conversion_uses_mono_16khz_pcm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        Path(command[-1]).write_bytes(b"wav")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("bili_subtitle.audio.subprocess.run", run)
    source = tmp_path / "audio.m4a"
    source.write_bytes(b"audio")
    target = tmp_path / "audio.wav"

    result = FFmpegConverter().convert(source, target)

    assert result == target
    assert commands[0][-1] == str(target)
    assert commands[0][commands[0].index("-ar") + 1] == "16000"
    assert commands[0][commands[0].index("-ac") + 1] == "1"
    assert commands[0][commands[0].index("-c:a") + 1] == "pcm_s16le"


def test_ffmpeg_error_is_not_silently_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "invalid audio")

    monkeypatch.setattr("bili_subtitle.audio.subprocess.run", run)

    with pytest.raises(AudioConversionError) as error:
        FFmpegConverter().convert(tmp_path / "in.m4a", tmp_path / "out.wav")

    assert error.value.code == "FFMPEG_CONVERSION_FAILED"
    assert "invalid audio" in str(error.value)
