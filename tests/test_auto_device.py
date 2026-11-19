from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from bili_subtitle import cli
from bili_subtitle.models import BatchResult, PartResult, RunStatus, VideoPart, VideoRef

runner = CliRunner()


class FakePipeline:
    def __init__(self, part: VideoPart, captured: list[Any]) -> None:
        self.part = part
        self.captured = captured

    def extract(self, ref: VideoRef, options: Any) -> BatchResult:
        self.captured.append(options)
        return BatchResult(results=[PartResult(status=RunStatus.SUCCEEDED, part=self.part)])


@pytest.mark.parametrize(
    ("cuda_available", "expected_device", "expected_compute_type"),
    [(True, "cuda", "float16"), (False, "cpu", "int8")],
)
def test_auto_device_selection(
    monkeypatch: pytest.MonkeyPatch,
    video_part: VideoPart,
    cuda_available: bool,
    expected_device: str,
    expected_compute_type: str,
) -> None:
    captured: list[Any] = []
    monkeypatch.setattr(cli, "cuda_is_available", lambda: cuda_available, raising=False)
    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda options: FakePipeline(video_part, captured),
    )

    result = runner.invoke(app=cli.app, args=["extract", video_part.bvid])

    assert result.exit_code == 0
    assert captured[0].asr.device == expected_device
    assert captured[0].asr.compute_type == expected_compute_type


def test_explicit_cpu_is_not_replaced_by_auto_detection(
    monkeypatch: pytest.MonkeyPatch, video_part: VideoPart
) -> None:
    captured: list[Any] = []

    def fail_if_called() -> bool:
        raise AssertionError("CUDA auto detection should not run for explicit CPU")

    monkeypatch.setattr(cli, "cuda_is_available", fail_if_called, raising=False)
    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda options: FakePipeline(video_part, captured),
    )

    result = runner.invoke(cli.app, ["extract", video_part.bvid, "--device", "cpu"])

    assert result.exit_code == 0
    assert captured[0].asr.device == "cpu"
    assert captured[0].asr.compute_type == "int8"


def test_cuda_probe_returns_false_when_runtime_cannot_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bili_subtitle.asr import cuda_is_available

    def broken_import(name: str) -> None:
        raise OSError("CUDA runtime missing")

    monkeypatch.setattr("bili_subtitle.asr.importlib.import_module", broken_import)

    assert cuda_is_available() is False


def test_cuda_probe_requires_cuda_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bili_subtitle import asr

    fake_ctranslate2 = SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda device: {"float16"},
    )
    monkeypatch.setattr(
        asr.importlib,
        "import_module",
        lambda name: fake_ctranslate2,
    )
    monkeypatch.setattr(asr, "_load_cuda_library", lambda name: False, raising=False)

    assert asr.cuda_is_available() is False
