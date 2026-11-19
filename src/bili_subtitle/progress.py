from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from bili_subtitle.errors import ProgressError
from bili_subtitle.models import (
    ExtractionOptions,
    PartResult,
    RunStatus,
    SubtitleSource,
    Transcript,
    Video,
    VideoPart,
)
from bili_subtitle.storage import ResultStore, StoredOutput


class PageProgress(BaseModel):
    page: int = Field(ge=1)
    cid: str
    title: str
    status: RunStatus = RunStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    fingerprint: str | None = None
    source: SubtitleSource | None = None
    stage_message: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    srt_path: str | None = None
    transcript_path: str | None = None
    manifest_path: str | None = None
    updated_at: datetime


class BatchProgress(BaseModel):
    schema_version: Literal[1] = 1
    bvid: str
    total_pages: int = Field(ge=1)
    selected_pages: list[int] = Field(default_factory=list)
    status: RunStatus
    created_at: datetime
    updated_at: datetime
    pages: list[PageProgress] = Field(default_factory=list)


def _progress_path(output_root: Path, bvid: str) -> Path:
    return output_root / bvid / "progress.json"


def load_progress(output_root: Path, bvid: str) -> BatchProgress:
    path = _progress_path(Path(output_root), bvid)
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ProgressError(
            f"没有找到进度账本：{path}。请先执行 extract。",
            code="PROGRESS_NOT_FOUND",
        ) from error
    try:
        return BatchProgress.model_validate_json(content)
    except (ValidationError, ValueError) as error:
        raise ProgressError(
            f"进度账本格式无效：{path}；{error}",
            code="PROGRESS_INVALID",
        ) from error


class ProgressStore:
    def __init__(self, result_store: ResultStore, bvid: str) -> None:
        self.result_store = result_store
        self.bvid = bvid
        self.video_dir = result_store.output_root / bvid
        self.path = _progress_path(result_store.output_root, bvid)
        self._progress: BatchProgress | None = None
        self._lock = RLock()

    def start(
        self,
        video: Video,
        parts: list[VideoPart],
        options: ExtractionOptions,
    ) -> None:
        now = datetime.now(UTC)
        try:
            previous = load_progress(self.result_store.output_root, self.bvid)
            previous_pages = {page.page: page for page in previous.pages}
            created_at = previous.created_at
        except ProgressError as error:
            if error.code != "PROGRESS_NOT_FOUND":
                raise
            previous_pages = {}
            created_at = now

        pages: list[PageProgress] = []
        for part in parts:
            prior = previous_pages.get(part.page)
            fingerprint = self.result_store.fingerprint(part, options)
            reusable = self.result_store.find_reusable(part, options)
            page = PageProgress(
                page=part.page,
                cid=part.cid,
                title=part.title,
                attempts=prior.attempts if prior is not None else 0,
                fingerprint=fingerprint,
                source=prior.source if prior is not None else None,
                updated_at=now,
            )
            if reusable is not None:
                page.status = RunStatus.SUCCEEDED
                self._set_outputs(page, reusable)
                if page.source is None:
                    page.source = self._read_source(reusable)
            pages.append(page)

        self._progress = BatchProgress(
            bvid=self.bvid,
            total_pages=max(video.total_pages, len(video.parts), len(parts)),
            selected_pages=[part.page for part in parts],
            status=RunStatus.IN_PROGRESS,
            created_at=created_at,
            updated_at=now,
            pages=pages,
        )
        self._save()

    def _read_source(self, output: StoredOutput) -> SubtitleSource | None:
        try:
            return Transcript.model_validate_json(
                output.transcript_path.read_bytes()
            ).subtitle.source
        except (OSError, ValidationError, ValueError):
            return None

    def _require_progress(self) -> BatchProgress:
        if self._progress is None:
            raise ProgressError("进度账本尚未初始化", code="PROGRESS_NOT_STARTED")
        return self._progress

    def _page(self, page_number: int) -> PageProgress:
        progress = self._require_progress()
        try:
            return next(page for page in progress.pages if page.page == page_number)
        except StopIteration as error:
            raise ProgressError(
                f"进度账本中没有第 {page_number} 分 P",
                code="PROGRESS_PAGE_NOT_FOUND",
            ) from error

    def mark_stage(
        self,
        part: VideoPart,
        options: ExtractionOptions,
        status: RunStatus,
        message: str,
    ) -> None:
        with self._lock:
            page = self._page(part.page)
            if page.status == RunStatus.PENDING:
                page.attempts += 1
            page.status = status
            page.stage_message = message
            page.fingerprint = self.result_store.fingerprint(part, options)
            page.updated_at = datetime.now(UTC)
            self._save()

    def complete(self, result: PartResult, options: ExtractionOptions) -> None:
        with self._lock:
            page = self._page(result.part.page)
            page.status = result.status
            page.fingerprint = self.result_store.fingerprint(result.part, options)
            page.error_code = result.error_code
            page.error_message = result.error_message
            page.stage_message = None
            page.updated_at = datetime.now(UTC)
            if result.source is not None:
                page.source = result.source
            page.srt_path = self._relative(result.srt_path)
            page.transcript_path = self._relative(result.transcript_path)
            page.manifest_path = self._relative(result.manifest_path)
            self._save()

    def _set_outputs(self, page: PageProgress, output: StoredOutput) -> None:
        page.srt_path = self._relative(output.srt_path)
        page.transcript_path = self._relative(output.transcript_path)
        page.manifest_path = self._relative(output.manifest_path)

    def _relative(self, path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            return path.relative_to(self.video_dir).as_posix()
        except ValueError:
            return str(path)

    def finalize(self, status: RunStatus) -> None:
        with self._lock:
            progress = self._require_progress()
            progress.status = status
            progress.updated_at = datetime.now(UTC)
            self._save()

    def _save(self) -> None:
        progress = self._require_progress()
        self.video_dir.mkdir(parents=True, exist_ok=True)
        content = (
            json.dumps(progress.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.video_dir,
            prefix=".progress-",
            suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "wb") as temporary_file:
                temporary_file.write(content)
            os.replace(temporary_name, self.path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
