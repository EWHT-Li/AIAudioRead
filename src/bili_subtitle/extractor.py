from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, cast

from yt_dlp import YoutubeDL

from bili_subtitle.errors import AudioDownloadError, ExtractorError, SubtitleDownloadError
from bili_subtitle.models import (
    RawSubtitle,
    SubtitleTrack,
    TrackKind,
    Video,
    VideoPart,
    VideoRef,
)

YdlFactory = Callable[[dict[str, Any]], AbstractContextManager[Any]]


def _default_ydl_factory(options: dict[str, Any]) -> AbstractContextManager[Any]:
    return cast(AbstractContextManager[Any], YoutubeDL(options))


class BilibiliExtractor:
    def __init__(
        self,
        cookies_file: Path | None = None,
        *,
        ydl_factory: YdlFactory | None = None,
    ) -> None:
        self.cookies_file = cookies_file
        self._ydl_factory = ydl_factory or _default_ydl_factory

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": False,
            "retries": 3,
            "extractor_retries": 3,
            "socket_timeout": 30,
        }
        if self.cookies_file is not None:
            options["cookiefile"] = str(self.cookies_file)
        return options

    def fetch_metadata(self, ref: VideoRef, all_pages: bool = False) -> Video:
        options = self._options()
        if not all_pages:
            options["playlist_items"] = str(ref.page)
        request_url = f"https://www.bilibili.com/video/{ref.bvid}/"
        try:
            with self._ydl_factory(options) as ydl:
                info = ydl.extract_info(request_url, download=False)
        except Exception as error:
            raise ExtractorError(
                f"视频元数据获取失败：{error}",
                code="METADATA_FETCH_FAILED",
                stage="metadata",
            ) from error

        try:
            total_pages = info.get("playlist_count")
            if not all_pages and not total_pages:
                total_pages = self.discover_page_count(ref)
            return self._parse_video(ref, info, total_pages=total_pages)
        except ExtractorError:
            raise
        except Exception as error:
            raise ExtractorError(
                f"视频元数据格式无法解析：{error}",
                code="METADATA_PARSE_FAILED",
                stage="metadata",
            ) from error

    def discover_page_count(self, ref: VideoRef) -> int:
        options = self._options()
        options["extract_flat"] = True
        request_url = f"https://www.bilibili.com/video/{ref.bvid}/"
        try:
            with self._ydl_factory(options) as ydl:
                info = ydl.extract_info(request_url, download=False)
            entries = list(info.get("entries") or [])
            return max(1, int(info.get("playlist_count") or len(entries) or 1))
        except Exception as error:
            raise ExtractorError(
                f"视频分 P 数量探测失败：{error}",
                code="PAGE_COUNT_FAILED",
                stage="metadata",
            ) from error

    def _parse_video(
        self,
        ref: VideoRef,
        info: dict[str, Any],
        *,
        total_pages: int | None = None,
    ) -> Video:
        raw_entries = info.get("entries") if isinstance(info, dict) else None
        if raw_entries is None:
            raw_entries = [info]
        entries = [entry for entry in raw_entries if isinstance(entry, dict)]
        parts: list[VideoPart] = []

        for fallback_index, entry in enumerate(entries, 1):
            page = int(entry.get("page") or entry.get("playlist_index") or ref.page)
            if len(entries) == 1 and "page" not in entry and "playlist_index" not in entry:
                page = ref.page
            duration = entry.get("duration")
            try:
                duration_ms = max(0, round(float(duration) * 1000)) if duration is not None else 0
            except (TypeError, ValueError):
                duration_ms = 0
            tracks = self._parse_tracks(entry, "subtitles", TrackKind.MANUAL)
            tracks += self._parse_tracks(entry, "automatic_captions", TrackKind.AUTOMATIC)
            parts.append(
                VideoPart(
                    bvid=ref.bvid,
                    cid=str(entry.get("cid") or entry.get("id") or fallback_index),
                    page=page,
                    title=str(entry.get("title") or info.get("title") or ref.bvid),
                    duration_ms=duration_ms,
                    requested_url=(f"https://www.bilibili.com/video/{ref.bvid}/?p={page}"),
                    tracks=tracks,
                )
            )

        if not parts:
            raise ExtractorError(
                "没有读取到可处理的视频分 P",
                code="METADATA_EMPTY",
                stage="metadata",
            )
        resolved_total = max(
            len(parts),
            int(total_pages or info.get("playlist_count") or len(parts)),
        )
        return Video(
            bvid=ref.bvid,
            title=str(info.get("title") or parts[0].title),
            total_pages=resolved_total,
            parts=parts,
        )

    @staticmethod
    def _parse_tracks(entry: dict[str, Any], key: str, kind: TrackKind) -> list[SubtitleTrack]:
        tracks: list[SubtitleTrack] = []
        languages = entry.get(key) or {}
        if not isinstance(languages, dict):
            return tracks
        extension_priority = {"json": 0, "srt": 1, "vtt": 2}
        for language, formats in languages.items():
            language_code = str(language)
            if language_code.casefold() == "danmaku" or not isinstance(formats, list):
                continue
            ordered = sorted(
                (
                    item
                    for item in formats
                    if isinstance(item, dict) and (item.get("url") or item.get("data") is not None)
                ),
                key=lambda item: extension_priority.get(str(item.get("ext", "")), 10),
            )
            track_kind = TrackKind.AUTOMATIC if language_code.casefold().startswith("ai-") else kind
            for subtitle_format in ordered:
                url = subtitle_format.get("url")
                data = subtitle_format.get("data")
                tracks.append(
                    SubtitleTrack(
                        language=language_code,
                        kind=track_kind,
                        url=str(url) if url is not None else None,
                        data=str(data) if data is not None else None,
                        extension=str(subtitle_format.get("ext") or "json"),
                        name=subtitle_format.get("name"),
                    )
                )
        return tracks

    def download_subtitle(self, track: SubtitleTrack) -> RawSubtitle:
        if track.data is not None:
            return RawSubtitle(data=track.data.encode("utf-8"), extension=track.extension)
        if track.url is None:
            raise SubtitleDownloadError("字幕轨缺少可用下载地址或内嵌内容")
        try:
            with self._ydl_factory(self._options()) as ydl:
                response = ydl.urlopen(track.url)
                data = response.read()
        except Exception as error:
            raise SubtitleDownloadError(f"字幕下载失败：{error}") from error
        return RawSubtitle(data=data, extension=track.extension)

    def download_audio(self, part: VideoPart, destination: Path) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        options = self._options()
        options.update(
            {
                "skip_download": False,
                "format": "bestaudio/best",
                "noplaylist": True,
                "outtmpl": str(destination / "audio.%(ext)s"),
            }
        )
        try:
            with self._ydl_factory(options) as ydl:
                info = ydl.extract_info(part.requested_url, download=True)
                requested = info.get("requested_downloads") or []
                filepath = requested[0].get("filepath") if requested else info.get("filepath")
                if filepath:
                    audio_path = Path(filepath)
                else:
                    candidates = [
                        path for path in destination.glob("audio.*") if path.suffix != ".part"
                    ]
                    if len(candidates) != 1:
                        raise AudioDownloadError("无法定位 yt-dlp 下载的音频文件")
                    audio_path = candidates[0]
        except AudioDownloadError:
            raise
        except Exception as error:
            raise AudioDownloadError(f"音频下载失败：{error}") from error

        if not audio_path.is_file():
            raise AudioDownloadError(f"音频下载后文件不存在：{audio_path}")
        return audio_path
