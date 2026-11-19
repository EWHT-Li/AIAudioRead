from pathlib import Path
from typing import Any

import pytest
from conftest import make_track

from bili_subtitle.errors import ExtractorError
from bili_subtitle.extractor import BilibiliExtractor
from bili_subtitle.models import TrackKind, VideoRef


class FakeYdl:
    def __init__(self, info: dict[str, Any], subtitle: bytes = b"subtitle") -> None:
        self.info = info
        self.subtitle = subtitle
        self.calls: list[tuple[str, bool]] = []
        self.options: dict[str, Any] = {}

    def __enter__(self) -> "FakeYdl":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def extract_info(self, url: str, download: bool) -> dict[str, Any]:
        self.calls.append((url, download))
        if isinstance(self.info, Exception):
            raise self.info
        return self.info

    def urlopen(self, url: str) -> Any:
        class Response:
            def __init__(self, content: bytes) -> None:
                self.content = content

            def read(self) -> bytes:
                return self.content

        return Response(self.subtitle)


def playlist_info() -> dict[str, Any]:
    return {
        "_type": "playlist",
        "title": "分 P 视频",
        "entries": [
            {
                "id": "BV1ab411c7XY_1",
                "cid": "111",
                "playlist_index": 1,
                "title": "第一集",
                "duration": 1.25,
                "webpage_url": "https://www.bilibili.com/video/BV1ab411c7XY/?p=1",
                "subtitles": {"zh-CN": [{"url": "https://example.test/zh.json", "ext": "json"}]},
                "automatic_captions": {},
            },
            {
                "id": "BV1ab411c7XY_2",
                "cid": "222",
                "playlist_index": 2,
                "title": "第二集",
                "duration": 2,
                "webpage_url": "https://www.bilibili.com/video/BV1ab411c7XY/?p=2",
                "subtitles": {},
                "automatic_captions": {
                    "ai-zh": [{"url": "https://example.test/auto.json", "ext": "json"}]
                },
            },
        ],
    }


def test_metadata_is_normalized_into_parts_and_tracks() -> None:
    instances: list[FakeYdl] = []

    def factory(options: dict[str, Any]) -> FakeYdl:
        instance = FakeYdl(playlist_info())
        instance.options = options
        instances.append(instance)
        return instance

    extractor = BilibiliExtractor(ydl_factory=factory)
    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY"), all_pages=True)

    assert [part.page for part in video.parts] == [1, 2]
    assert video.parts[0].duration_ms == 1250
    assert video.parts[0].tracks[0].kind == TrackKind.MANUAL
    assert video.parts[1].tracks[0].kind == TrackKind.AUTOMATIC
    assert instances[0].options["skip_download"] is True
    assert "playlist_items" not in instances[0].options


def test_all_pages_fetch_uses_video_root_and_preserves_total_count() -> None:
    instance = FakeYdl(playlist_info())
    instance.info["playlist_count"] = 70
    extractor = BilibiliExtractor(ydl_factory=lambda options: instance)

    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY"), all_pages=True)

    assert instance.calls[0][0] == "https://www.bilibili.com/video/BV1ab411c7XY/"
    assert video.total_pages == 70


def test_single_page_is_requested_from_yt_dlp() -> None:
    captured: list[dict[str, Any]] = []

    def factory(options: dict[str, Any]) -> FakeYdl:
        captured.append(options)
        info = playlist_info()
        info["entries"] = [info["entries"][1]]
        return FakeYdl(info)

    extractor = BilibiliExtractor(ydl_factory=factory)
    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY").with_page(2))

    assert video.parts[0].page == 2
    assert captured[0]["playlist_items"] == "2"


def test_single_page_root_request_preserves_playlist_total() -> None:
    instance = FakeYdl(playlist_info())
    instance.info["playlist_count"] = 70
    instance.info["entries"] = [instance.info["entries"][1]]
    extractor = BilibiliExtractor(ydl_factory=lambda options: instance)

    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY").with_page(2))

    assert instance.calls[0][0] == "https://www.bilibili.com/video/BV1ab411c7XY/"
    assert video.total_pages == 70
    assert video.parts[0].page == 2


def test_single_page_uses_flat_probe_when_playlist_total_is_missing() -> None:
    full_info = playlist_info()
    full_info["entries"] = [full_info["entries"][0]]
    flat_info = {
        "_type": "playlist",
        "entries": [
            {"url": f"https://www.bilibili.com/video/BV1ab411c7XY?p={page}"}
            for page in range(1, 71)
        ],
    }
    instances: list[FakeYdl] = []

    def factory(options: dict[str, Any]) -> FakeYdl:
        instance = FakeYdl(flat_info if options.get("extract_flat") else full_info)
        instance.options = options
        instances.append(instance)
        return instance

    extractor = BilibiliExtractor(ydl_factory=factory)
    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY"))

    assert video.total_pages == 70
    assert len(video.parts) == 1
    assert len(instances) == 2
    assert instances[1].options["extract_flat"] is True


def test_metadata_error_has_a_specific_stage() -> None:
    extractor = BilibiliExtractor(ydl_factory=lambda options: FakeYdl(RuntimeError("offline")))

    with pytest.raises(ExtractorError) as error:
        extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY"))

    assert error.value.code == "METADATA_FETCH_FAILED"
    assert error.value.stage == "metadata"


def test_embedded_srt_is_used_and_danmaku_is_ignored() -> None:
    srt = "1\n00:00:00,000 --> 00:00:01,000\n内嵌字幕\n"
    info = {
        "id": "BV1ab411c7XY",
        "title": "内嵌字幕视频",
        "duration": 1,
        "subtitles": {
            "danmaku": [{"url": "https://example.test/danmaku.xml", "ext": "xml"}],
            "ai-zh": [{"data": srt, "ext": "srt"}],
        },
        "automatic_captions": {},
    }
    extractor = BilibiliExtractor(ydl_factory=lambda options: FakeYdl(info))

    video = extractor.fetch_metadata(VideoRef.parse("BV1ab411c7XY"))

    assert len(video.parts[0].tracks) == 1
    track = video.parts[0].tracks[0]
    assert track.language == "ai-zh"
    assert track.kind == TrackKind.AUTOMATIC
    assert track.data == srt
    assert extractor.download_subtitle(track).data == srt.encode()


def test_subtitle_download_returns_raw_content() -> None:
    extractor = BilibiliExtractor(ydl_factory=lambda options: FakeYdl({}, subtitle=b'{"body": []}'))

    raw = extractor.download_subtitle(make_track())

    assert raw.data == b'{"body": []}'
    assert raw.extension == "json"


def test_audio_download_uses_yt_dlp_reported_filepath(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.m4a"
    audio_path.write_bytes(b"audio")
    info = {"requested_downloads": [{"filepath": str(audio_path)}]}
    captured: list[dict[str, Any]] = []

    def factory(options: dict[str, Any]) -> FakeYdl:
        captured.append(options)
        return FakeYdl(info)

    from bili_subtitle.models import VideoPart

    part = VideoPart(
        bvid="BV1ab411c7XY",
        cid="111",
        page=1,
        title="第一集",
        duration_ms=1000,
        requested_url="https://www.bilibili.com/video/BV1ab411c7XY/?p=1",
    )
    result = BilibiliExtractor(ydl_factory=factory).download_audio(part, tmp_path)

    assert result == audio_path
    assert captured[0]["format"] == "bestaudio/best"
    assert captured[0]["noplaylist"] is True
