from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from bili_subtitle.errors import AudioConversionError, PreflightError


class FFmpegConverter:
    def __init__(self, executable: str = "ffmpeg") -> None:
        self.executable = executable

    def preflight(self) -> None:
        if shutil.which(self.executable) is None:
            raise PreflightError(
                f"找不到 FFmpeg：{self.executable}。请安装 FFmpeg 并加入 PATH，"
                "或通过 --ffmpeg-path 指定程序路径；仅提取已有字幕不需要 FFmpeg。",
                code="FFMPEG_NOT_FOUND",
            )

    def convert(self, source: Path, target: Path) -> Path:
        command = [
            self.executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError as error:
            raise AudioConversionError(f"无法启动 FFmpeg：{error}") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "unknown error").strip()
            raise AudioConversionError(f"FFmpeg 转码失败：{detail[-2000:]}")
        if not target.is_file():
            raise AudioConversionError("FFmpeg 未生成预期 WAV 文件")
        return target
