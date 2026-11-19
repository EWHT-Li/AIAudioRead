from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from bili_subtitle.asr import FasterWhisperRecognizer, cuda_is_available
from bili_subtitle.audio import FFmpegConverter
from bili_subtitle.compose import compose_file
from bili_subtitle.errors import AppError, InputError
from bili_subtitle.extractor import BilibiliExtractor
from bili_subtitle.models import (
    AsrConfig,
    AsrMode,
    ExtractionOptions,
    RunStatus,
    VideoPart,
    VideoRef,
)
from bili_subtitle.pipeline import ExtractionPipeline
from bili_subtitle.progress import load_progress
from bili_subtitle.storage import ResultStore

app = typer.Typer(
    name="bili-subtitle",
    help="提取 B 站视频字幕；无可用字幕时使用本地 ASR。",
    no_args_is_help=True,
)
console = Console()
error_console = Console(stderr=True)


class DeviceChoice(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class RichReporter:
    def stage(self, part: VideoPart, status: RunStatus, message: str) -> None:
        console.print(f"[p{part.page:03d}] {message}")


def build_extractor(cookies_file: Path | None) -> BilibiliExtractor:
    return BilibiliExtractor(cookies_file=cookies_file)


def build_pipeline(options: ExtractionOptions) -> ExtractionPipeline:
    return ExtractionPipeline(
        extractor=build_extractor(options.cookies_file),
        converter=FFmpegConverter(options.ffmpeg_path),
        recognizer=FasterWhisperRecognizer(options.asr),
        store=ResultStore(options.output_dir),
        reporter=RichReporter(),
    )


def _report_error(error: AppError) -> None:
    error_console.print(f"[{error.code}] {error.message}")


@app.command("inspect")
def inspect_video(
    source: Annotated[str, typer.Argument(help="B 站视频 URL 或 BV 号")],
    cookies_file: Annotated[
        Path | None,
        typer.Option("--cookies-file", envvar="BILI_SUBTITLE_COOKIES_FILE"),
    ] = None,
) -> None:
    """查看视频分 P 和字幕轨，不下载媒体或模型。"""
    try:
        ref = VideoRef.parse(source)
        video = build_extractor(cookies_file).fetch_metadata(ref, all_pages=True)
    except AppError as error:
        _report_error(error)
        raise typer.Exit(code=2 if isinstance(error, InputError) else 1) from error

    console.print(f"[bold]{video.title}[/bold] ({video.bvid})")
    console.print(f"共 {video.total_pages} 个分 P")
    table = Table("分 P", "CID", "标题", "时长", "字幕轨")
    for part in video.parts:
        tracks = (
            ", ".join(f"{track.language}({track.kind.value})" for track in part.tracks)
            or "无（提取时将使用 ASR）"
        )
        table.add_row(
            str(part.page),
            part.cid,
            part.title,
            f"{part.duration_ms / 1000:.1f}s",
            tracks,
        )
    console.print(table)


@app.command("extract")
def extract_video(
    source: Annotated[str, typer.Argument(help="B 站视频 URL 或 BV 号")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("output"),
    page: Annotated[int | None, typer.Option("--page", min=1)] = None,
    all_pages: Annotated[bool, typer.Option("--all-pages")] = False,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, max=8, help="分 P 并发数，ASR 仍串行")
    ] = 1,
    language: Annotated[str | None, typer.Option("--lang")] = None,
    asr_mode: Annotated[AsrMode, typer.Option("--asr-mode")] = AsrMode.AUTO,
    device: Annotated[
        DeviceChoice, typer.Option("--device", help="auto 自动选择 CPU/CUDA")
    ] = DeviceChoice.AUTO,
    model: Annotated[str, typer.Option("--model")] = "small",
    compute_type: Annotated[str | None, typer.Option("--compute-type")] = None,
    model_cache: Annotated[Path | None, typer.Option("--model-cache")] = None,
    ffmpeg_path: Annotated[
        str, typer.Option("--ffmpeg-path", envvar="BILI_SUBTITLE_FFMPEG")
    ] = "ffmpeg",
    cookies_file: Annotated[
        Path | None,
        typer.Option("--cookies-file", envvar="BILI_SUBTITLE_COOKIES_FILE"),
    ] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
    keep_temp: Annotated[bool, typer.Option("--keep-temp")] = False,
) -> None:
    """按分 P 提取字幕，无可用字幕时自动执行本地 ASR。"""
    if page is not None and all_pages:
        error_console.print("[INVALID_OPTIONS] --page 与 --all-pages 不能同时使用")
        raise typer.Exit(code=2)

    try:
        ref = VideoRef.parse(source)
        if page is not None:
            ref = ref.with_page(page)
        if device == DeviceChoice.AUTO:
            selected_device = "cuda" if cuda_is_available() else "cpu"
            console.print(f"自动选择计算设备：{selected_device}")
        else:
            selected_device = device.value
        asr = AsrConfig(
            model=model,
            device=selected_device,  # type: ignore[arg-type]
            compute_type=compute_type or ("float16" if selected_device == "cuda" else "int8"),
            model_cache=model_cache,
        )
        options = ExtractionOptions(
            output_dir=output,
            language=language,
            asr_mode=asr_mode,
            asr=asr,
            all_pages=all_pages,
            concurrency=concurrency,
            overwrite=overwrite,
            keep_temp=keep_temp,
            cookies_file=cookies_file,
            ffmpeg_path=ffmpeg_path,
        )
        batch = build_pipeline(options).extract(ref, options)
    except ValidationError as error:
        error_console.print(f"[INVALID_OPTIONS] {error}")
        raise typer.Exit(code=2) from error
    except AppError as error:
        _report_error(error)
        raise typer.Exit(code=2 if isinstance(error, InputError) else 1) from error
    except KeyboardInterrupt as error:
        error_console.print("已取消，临时文件已清理。")
        raise typer.Exit(code=130) from error

    for item in batch.results:
        message = f"p{item.part.page:03d}: {item.status.value}"
        if item.srt_path is not None:
            message += f" → {item.srt_path}"
        if item.error_message:
            message += f" [{item.error_code}] {item.error_message}"
        console.print(message)
    if batch.progress_path is not None:
        console.print(f"进度账本 → {batch.progress_path}")
    raise typer.Exit(code=batch.exit_code)


@app.command("status")
def show_progress(
    source: Annotated[str, typer.Argument(help="B 站视频 URL 或 BV 号")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("output"),
) -> None:
    """查看已记录的分 P 提取进度，不访问网络。"""
    try:
        ref = VideoRef.parse(source)
        progress = load_progress(output, ref.bvid)
    except AppError as error:
        _report_error(error)
        raise typer.Exit(code=2 if isinstance(error, InputError) else 1) from error

    console.print(f"视频：{progress.bvid}")
    console.print(f"总分 P 数：{progress.total_pages}")
    console.print(f"本次选择：{progress.selected_pages}")
    console.print(f"本次任务状态：{progress.status.value}")
    table = Table("分 P", "标题", "状态", "尝试次数", "错误")
    for page in progress.pages:
        table.add_row(
            str(page.page),
            page.title,
            page.status.value,
            str(page.attempts),
            page.error_code or "",
        )
    console.print(table)
    console.print(f"进度账本：{output / ref.bvid / 'progress.json'}")


@app.command("compose")
def compose_article(
    input_json: Annotated[Path, typer.Argument(help="extract 生成的结果 JSON")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Markdown 输出路径")] = None,
    paragraph_seconds: Annotated[int, typer.Option("--paragraph-seconds", min=5, max=300)] = 30,
    timestamps: Annotated[bool, typer.Option("--timestamps", help="在段落前保留起止时间")] = False,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
) -> None:
    """将结果 JSON 聚合成包含视频信息和分段正文的 Markdown 文字稿。"""
    try:
        destination = compose_file(
            input_json,
            output,
            paragraph_seconds=paragraph_seconds,
            include_timestamps=timestamps,
            overwrite=overwrite,
        )
    except AppError as error:
        _report_error(error)
        raise typer.Exit(code=1) from error
    console.print(f"文字稿已生成 → {destination}")


def main() -> None:
    app()
