from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from bili_subtitle import cli
from bili_subtitle.models import (
    AsrMode,
    BatchResult,
    PartResult,
    RunStatus,
    Video,
    VideoRef,
)

runner = CliRunner()


def test_help_exposes_inspect_and_extract() -> None:
    result = runner.invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    assert "inspect" in result.output
    assert "extract" in result.output


def test_page_and_all_pages_are_mutually_exclusive() -> None:
    called = False

    def build_pipeline(options: Any) -> Any:
        nonlocal called
        called = True

    from unittest.mock import patch

    with patch.object(cli, "build_pipeline", build_pipeline):
        result = runner.invoke(
            cli.app,
            ["extract", "BV1ab411c7XY", "--page", "2", "--all-pages"],
        )

    assert result.exit_code == 2
    assert called is False


def test_inspect_prints_video_parts(monkeypatch: Any, video_part: Any) -> None:
    class Extractor:
        def fetch_metadata(self, ref: VideoRef, all_pages: bool = True) -> Video:
            return Video(bvid=ref.bvid, title="测试标题", parts=[video_part])

    monkeypatch.setattr(cli, "build_extractor", lambda cookies_file: Extractor())

    result = runner.invoke(cli.app, ["inspect", "BV1ab411c7XY"])

    assert result.exit_code == 0
    assert "测试标题" in result.output
    assert "共 1 个分 P" in result.output
    assert "第一" not in result.output or "测试视频" in result.output


def test_extract_maps_cuda_defaults_and_page_override(
    monkeypatch: Any, tmp_path: Path, video_part: Any
) -> None:
    captured: list[Any] = []

    class Pipeline:
        def extract(self, ref: VideoRef, options: Any) -> BatchResult:
            captured.append((ref, options))
            return BatchResult(
                results=[
                    PartResult(
                        status=RunStatus.SUCCEEDED,
                        part=video_part,
                    )
                ]
            )

    monkeypatch.setattr(cli, "build_pipeline", lambda options: Pipeline())

    result = runner.invoke(
        cli.app,
        [
            "extract",
            "BV1ab411c7XY",
            "--page",
            "2",
            "--device",
            "cuda",
            "--output",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    ref, options = captured[0]
    assert ref.page == 2
    assert options.asr.device == "cuda"
    assert options.asr.compute_type == "float16"
    assert options.asr_mode == AsrMode.AUTO


def test_extract_returns_nonzero_for_partial_failure(monkeypatch: Any, video_part: Any) -> None:
    class Pipeline:
        def extract(self, ref: VideoRef, options: Any) -> BatchResult:
            return BatchResult(
                results=[
                    PartResult(
                        status=RunStatus.FAILED,
                        part=video_part,
                        error_code="NETWORK",
                        error_message="offline",
                    )
                ]
            )

    monkeypatch.setattr(cli, "build_pipeline", lambda options: Pipeline())

    result = runner.invoke(cli.app, ["extract", "BV1ab411c7XY"])

    assert result.exit_code == 1
    assert "offline" in result.output
