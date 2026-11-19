import threading
import time
from pathlib import Path

from typer.testing import CliRunner

from bili_subtitle.cli import app
from bili_subtitle.models import (
    AsrResult,
    RawSubtitle,
    RunStatus,
    SubtitleTrack,
    VideoPart,
    VideoRef,
)
from bili_subtitle.progress import load_progress
from conftest import make_track
from test_pipeline import FakeRecognizer, make_pipeline, options

runner = CliRunner()


def make_pages(video_part: VideoPart, count: int, *, with_subtitles: bool) -> list[VideoPart]:
    pages = []
    for page in range(1, count + 1):
        tracks = (
            [make_track(url=f"https://example.test/p{page:03d}.json")]
            if with_subtitles
            else []
        )
        pages.append(
            video_part.model_copy(
                update={
                    "page": page,
                    "cid": str(page),
                    "title": f"第 {page} 集",
                    "requested_url": (
                        f"https://www.bilibili.com/video/{video_part.bvid}/?p={page}"
                    ),
                    "tracks": tracks,
                }
            )
        )
    return pages


def test_three_workers_overlap_subtitle_downloads_and_preserve_page_order(
    tmp_path: Path, video_part: VideoPart
) -> None:
    parts = make_pages(video_part, 4, with_subtitles=True)
    pipeline, extractor, _, _ = make_pipeline(tmp_path, parts)
    lock = threading.Lock()
    active = 0
    maximum_active = 0
    original_download = extractor.download_subtitle

    def concurrent_download(track: SubtitleTrack) -> RawSubtitle:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return original_download(track)

    extractor.download_subtitle = concurrent_download  # type: ignore[method-assign]

    result = pipeline.extract(
        VideoRef.parse(video_part.bvid),
        options(tmp_path, all_pages=True, concurrency=3),
    )

    assert maximum_active >= 2
    assert [item.part.page for item in result.results] == [1, 2, 3, 4]
    assert all(item.status == RunStatus.SUCCEEDED for item in result.results)
    progress = load_progress(tmp_path, video_part.bvid)
    assert [page.status for page in progress.pages] == [RunStatus.SUCCEEDED] * 4
    assert [page.attempts for page in progress.pages] == [1, 1, 1, 1]


def test_asr_remains_serialized_when_page_workers_are_parallel(
    tmp_path: Path, video_part: VideoPart
) -> None:
    parts = make_pages(video_part, 3, with_subtitles=False)
    recognizer = FakeRecognizer()
    pipeline, _, _, _ = make_pipeline(tmp_path, parts, recognizer=recognizer)
    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def transcribe(audio_path: Path, language: str | None = None) -> AsrResult:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return AsrResult(
            segments=recognizer.segments,
            language="zh",
            model="small",
            device="cpu",
        )

    recognizer.transcribe = transcribe  # type: ignore[method-assign]

    result = pipeline.extract(
        VideoRef.parse(video_part.bvid),
        options(tmp_path, all_pages=True, concurrency=3),
    )

    assert maximum_active == 1
    assert all(item.status == RunStatus.SUCCEEDED for item in result.results)


def test_cli_accepts_concurrency_three(monkeypatch: object, video_part: VideoPart) -> None:
    from typing import Any
    from unittest.mock import patch

    from bili_subtitle import cli
    from bili_subtitle.models import BatchResult, PartResult

    captured: list[Any] = []

    class Pipeline:
        def extract(self, ref: VideoRef, options: object) -> BatchResult:
            captured.append(options)
            return BatchResult(
                results=[PartResult(status=RunStatus.SUCCEEDED, part=video_part)]
            )

    with patch.object(cli, "build_pipeline", lambda options: Pipeline()):
        result = runner.invoke(
            app,
            ["extract", video_part.bvid, "--concurrency", "3"],
        )

    assert result.exit_code == 0
    assert captured[0].concurrency == 3


def test_cli_rejects_zero_concurrency() -> None:
    result = runner.invoke(app, ["extract", "BV1ab411c7XY", "--concurrency", "0"])

    assert result.exit_code == 2
