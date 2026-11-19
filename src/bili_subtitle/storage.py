from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bili_subtitle import __version__
from bili_subtitle.errors import OutputExistsError
from bili_subtitle.models import (
    ExtractionOptions,
    RawSubtitle,
    RunManifest,
    RunStatus,
    Transcript,
    VideoPart,
)
from bili_subtitle.writers import transcript_to_srt


@dataclass(frozen=True)
class OutputPaths:
    video_dir: Path
    srt_path: Path
    transcript_path: Path
    manifest_path: Path
    raw_dir: Path


@dataclass(frozen=True)
class StoredOutput:
    srt_path: Path
    transcript_path: Path
    manifest_path: Path
    raw_path: Path | None = None


def _json_bytes(value: Any) -> bytes:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ResultStore:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def paths(self, part: VideoPart) -> OutputPaths:
        video_dir = self.output_root / part.bvid
        stem = f"p{part.page:03d}"
        return OutputPaths(
            video_dir=video_dir,
            srt_path=video_dir / f"{stem}.srt",
            transcript_path=video_dir / f"{stem}.json",
            manifest_path=video_dir / f"{stem}.run.json",
            raw_dir=video_dir / "raw",
        )

    def _fingerprint(
        self,
        part: VideoPart,
        options: ExtractionOptions,
        *,
        legacy: bool,
    ) -> str:
        exclude = {"model_cache"} if legacy else {"model_cache", "device", "compute_type"}
        payload = {
            "schema_version": 1 if legacy else 2,
            "bvid": part.bvid,
            "cid": part.cid,
            "page": part.page,
            "language": options.language,
            "asr_mode": options.asr_mode.value,
            "asr": options.asr.model_dump(mode="json", exclude=exclude),
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def fingerprint(self, part: VideoPart, options: ExtractionOptions) -> str:
        return self._fingerprint(part, options, legacy=False)

    def _legacy_fingerprint(self, part: VideoPart, options: ExtractionOptions) -> str:
        return self._fingerprint(part, options, legacy=True)

    def _legacy_fingerprints(self, part: VideoPart, options: ExtractionOptions) -> set[str]:
        runtime_configs: set[tuple[str, str]] = {
            (options.asr.device, options.asr.compute_type),
            ("cpu", "int8"),
            ("cuda", "float16"),
        }
        try:
            transcript = Transcript.model_validate_json(
                self.paths(part).transcript_path.read_bytes()
            )
            if transcript.subtitle.device is not None:
                runtime_configs.add(
                    (
                        transcript.subtitle.device,
                        str(
                            transcript.subtitle.parameters.get(
                                "compute_type", options.asr.compute_type
                            )
                        ),
                    )
                )
        except (OSError, ValueError):
            pass

        fingerprints: set[str] = set()
        for device, compute_type in runtime_configs:
            legacy_options = options.model_copy(
                update={
                    "asr": options.asr.model_copy(
                        update={"device": device, "compute_type": compute_type}
                    )
                }
            )
            fingerprints.add(self._legacy_fingerprint(part, legacy_options))
        return fingerprints

    def find_reusable(self, part: VideoPart, options: ExtractionOptions) -> StoredOutput | None:
        paths = self.paths(part)
        try:
            manifest = RunManifest.model_validate_json(paths.manifest_path.read_bytes())
            accepted_fingerprints = {
                self.fingerprint(part, options),
                *self._legacy_fingerprints(part, options),
            }
            if (
                manifest.status != RunStatus.SUCCEEDED
                or manifest.fingerprint not in accepted_fingerprints
            ):
                return None
            expected = {
                paths.srt_path.name: paths.srt_path,
                paths.transcript_path.name: paths.transcript_path,
            }
            raw_path: Path | None = None
            for name in manifest.outputs:
                if name.startswith("raw/"):
                    raw_path = paths.raw_dir / Path(name).name
                    expected[name] = raw_path
            if set(manifest.outputs) != set(expected):
                return None
            for name, path in expected.items():
                if not path.is_file() or _sha256(path.read_bytes()) != manifest.outputs[name]:
                    return None
            return StoredOutput(
                srt_path=paths.srt_path,
                transcript_path=paths.transcript_path,
                manifest_path=paths.manifest_path,
                raw_path=raw_path,
            )
        except (OSError, ValueError):
            return None

    def guard_outputs(self, part: VideoPart, options: ExtractionOptions) -> None:
        if options.overwrite:
            return
        paths = self.paths(part)
        existing = [path.name for path in (paths.srt_path, paths.transcript_path) if path.exists()]
        if existing:
            raise OutputExistsError(
                f"输出已存在或参数已变化：{', '.join(existing)}；确认重新生成时请使用 --overwrite"
            )

    def save_success(
        self,
        part: VideoPart,
        transcript: Transcript,
        options: ExtractionOptions,
        *,
        raw: RawSubtitle | None = None,
        warnings: list[str] | None = None,
        started_at: datetime | None = None,
    ) -> StoredOutput:
        self.guard_outputs(part, options)
        paths = self.paths(part)
        paths.video_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        run_duration_ms = 0
        if started_at is not None:
            run_duration_ms = max(0, int((now - started_at).total_seconds() * 1000))

        srt_data = transcript_to_srt(transcript).encode("utf-8")
        transcript_data = _json_bytes(transcript)
        artifacts: dict[str, bytes] = {
            paths.srt_path.name: srt_data,
            paths.transcript_path.name: transcript_data,
        }
        raw_path: Path | None = None
        if raw is not None:
            extension = re.sub(r"[^0-9A-Za-z]", "", raw.extension.lower()) or "txt"
            raw_path = paths.raw_dir / f"p{part.page:03d}.original.{extension}"
            artifacts[f"raw/{raw_path.name}"] = raw.data

        manifest = RunManifest(
            status=RunStatus.SUCCEEDED,
            fingerprint=self.fingerprint(part, options),
            video=part.to_info(),
            source=transcript.subtitle.source,
            created_at=now,
            run_duration_ms=run_duration_ms,
            tool_version=__version__,
            warnings=warnings or [],
            outputs={name: _sha256(data) for name, data in artifacts.items()},
        )

        with tempfile.TemporaryDirectory(dir=paths.video_dir, prefix=".tmp-") as temporary:
            temp_dir = Path(temporary)
            for name, data in artifacts.items():
                target = temp_dir / Path(name).name
                target.write_bytes(data)
            temp_manifest = temp_dir / paths.manifest_path.name
            temp_manifest.write_bytes(_json_bytes(manifest))

            if raw_path is not None:
                paths.raw_dir.mkdir(parents=True, exist_ok=True)
                os.replace(temp_dir / raw_path.name, raw_path)
            os.replace(temp_dir / paths.srt_path.name, paths.srt_path)
            os.replace(temp_dir / paths.transcript_path.name, paths.transcript_path)
            os.replace(temp_manifest, paths.manifest_path)

        return StoredOutput(
            srt_path=paths.srt_path,
            transcript_path=paths.transcript_path,
            manifest_path=paths.manifest_path,
            raw_path=raw_path,
        )

    def record_failure(
        self,
        part: VideoPart,
        options: ExtractionOptions,
        status: RunStatus,
        code: str,
        message: str,
        *,
        warnings: list[str] | None = None,
        started_at: datetime | None = None,
    ) -> Path:
        paths = self.paths(part)
        paths.video_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        duration_ms = 0
        if started_at is not None:
            duration_ms = max(0, int((now - started_at).total_seconds() * 1000))
        manifest = RunManifest(
            status=status,
            fingerprint=self.fingerprint(part, options),
            video=part.to_info(),
            created_at=now,
            run_duration_ms=duration_ms,
            tool_version=__version__,
            warnings=warnings or [],
            error_code=code,
            error_message=message,
        )
        descriptor, temp_name = tempfile.mkstemp(dir=paths.video_dir, prefix=".run-", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "wb") as temp_file:
                temp_file.write(_json_bytes(manifest))
            os.replace(temp_name, paths.manifest_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return paths.manifest_path
