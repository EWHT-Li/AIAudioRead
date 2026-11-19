from pathlib import Path

from conftest import make_track
from test_pipeline import make_pipeline, options
from typer.testing import CliRunner

from bili_subtitle.cli import app
from bili_subtitle.errors import SubtitleDownloadError
from bili_subtitle.models import RawSubtitle, RunStatus, SubtitleTrack, VideoPart, VideoRef
from bili_subtitle.progress import load_progress

runner = CliRunner()


def test_resume_uses_progress_and_skips_only_verified_pages(
    tmp_path: Path, video_part: VideoPart
) -> None:
    video_part.tracks = [make_track(url="https://example.test/p001.json")]
    second = video_part.model_copy(
        update={
            "page": 2,
            "cid": "222",
            "title": "第二集",
            "requested_url": "https://www.bilibili.com/video/BV1ab411c7XY/?p=2",
            "tracks": [make_track(url="https://example.test/p002.json")],
        }
    )
    pipeline, extractor, _, _ = make_pipeline(tmp_path, [video_part, second])
    original_download = extractor.download_subtitle

    def fail_second(track: SubtitleTrack) -> RawSubtitle:
        if "p002" in str(track.url):
            raise SubtitleDownloadError("offline")
        return original_download(track)

    extractor.download_subtitle = fail_second  # type: ignore[method-assign]
    config = options(tmp_path, all_pages=True)
    ref = VideoRef.parse(video_part.bvid)

    first = pipeline.extract(ref, config)

    assert first.progress_path == tmp_path / video_part.bvid / "progress.json"
    progress = load_progress(tmp_path, video_part.bvid)
    assert progress.total_pages == 2
    assert progress.selected_pages == [1, 2]
    assert progress.status == RunStatus.PARTIAL_SUCCESS
    assert [page.status for page in progress.pages] == [RunStatus.SUCCEEDED, RunStatus.FAILED]
    assert progress.pages[1].error_code == "SUBTITLE_DOWNLOAD_FAILED"
    assert [page.attempts for page in progress.pages] == [1, 1]

    extractor.download_subtitle = original_download  # type: ignore[method-assign]
    # Concurrency affects scheduling only and must not invalidate completed outputs.
    second_run = pipeline.extract(ref, config.model_copy(update={"concurrency": 3}))

    assert [item.status for item in second_run.results] == [RunStatus.SKIPPED, RunStatus.SUCCEEDED]
    resumed = load_progress(tmp_path, video_part.bvid)
    assert resumed.status == RunStatus.SUCCEEDED
    assert [page.status for page in resumed.pages] == [RunStatus.SKIPPED, RunStatus.SUCCEEDED]
    assert [page.attempts for page in resumed.pages] == [1, 2]
    assert resumed.pages[1].error_code is None
    # p1 succeeds once; p2 only reaches the real downloader on the resumed run.
    assert extractor.subtitle_calls == 2


def test_status_command_reads_saved_progress(tmp_path: Path, video_part: VideoPart) -> None:
    pipeline, _, _, _ = make_pipeline(tmp_path, [video_part])
    pipeline.extract(VideoRef.parse(video_part.bvid), options(tmp_path))

    result = runner.invoke(app, ["status", video_part.bvid, "--output", str(tmp_path)])

    assert result.exit_code == 0
    assert "总分 P 数：1" in result.output
    assert "succeeded" in result.output
