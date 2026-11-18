from pathlib import Path

import pytest

from bili_subtitle.errors import OutputExistsError
from bili_subtitle.models import (
    AsrConfig,
    ExtractionOptions,
    RawSubtitle,
    RunStatus,
    Segment,
    SubtitleMetadata,
    SubtitleSource,
    Transcript,
    VideoPart,
)
from bili_subtitle.storage import ResultStore


def make_transcript(part: VideoPart) -> Transcript:
    return Transcript(
        video=part.to_info(),
        subtitle=SubtitleMetadata(
            source=SubtitleSource.BILIBILI_MANUAL,
            language="zh-CN",
            is_auto_generated=False,
        ),
        segments=[Segment(index=1, start_ms=0, end_ms=1000, text="字幕")],
    )


def test_save_and_reuse_complete_result(tmp_path: Path, video_part: VideoPart) -> None:
    store = ResultStore(tmp_path)
    options = ExtractionOptions(language="zh", asr=AsrConfig())
    raw = RawSubtitle(data=b'{"body": []}', extension="json")

    saved = store.save_success(video_part, make_transcript(video_part), options, raw=raw)
    reused = store.find_reusable(video_part, options)

    assert saved.srt_path.read_text(encoding="utf-8").startswith("1\n")
    assert saved.transcript_path.exists()
    assert saved.raw_path is not None and saved.raw_path.read_bytes() == raw.data
    assert reused == saved


def test_changed_options_do_not_reuse_result(tmp_path: Path, video_part: VideoPart) -> None:
    store = ResultStore(tmp_path)
    options = ExtractionOptions()
    store.save_success(video_part, make_transcript(video_part), options)

    changed = options.model_copy(update={"language": "en"})

    assert store.find_reusable(video_part, changed) is None
    with pytest.raises(OutputExistsError):
        store.guard_outputs(video_part, changed)


def test_tampered_output_is_not_reused(tmp_path: Path, video_part: VideoPart) -> None:
    store = ResultStore(tmp_path)
    options = ExtractionOptions()
    saved = store.save_success(video_part, make_transcript(video_part), options)
    saved.srt_path.write_text("changed", encoding="utf-8")

    assert store.find_reusable(video_part, options) is None


def test_failed_run_can_be_retried_without_overwrite(
    tmp_path: Path, video_part: VideoPart
) -> None:
    store = ResultStore(tmp_path)
    options = ExtractionOptions()

    store.record_failure(video_part, options, RunStatus.FAILED, "NETWORK", "failed")
    store.guard_outputs(video_part, options)
    saved = store.save_success(video_part, make_transcript(video_part), options)

    assert saved.manifest_path.exists()
    assert saved.srt_path.exists()


def test_partial_output_requires_explicit_overwrite(
    tmp_path: Path, video_part: VideoPart
) -> None:
    store = ResultStore(tmp_path)
    options = ExtractionOptions()
    paths = store.paths(video_part)
    paths.srt_path.parent.mkdir(parents=True)
    paths.srt_path.write_text("partial", encoding="utf-8")

    with pytest.raises(OutputExistsError):
        store.guard_outputs(video_part, options)
