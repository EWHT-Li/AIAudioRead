from bili_subtitle.errors import SubtitleSelectionError
from bili_subtitle.models import SubtitleTrack, TrackKind, VideoPart


def language_matches(actual: str, requested: str) -> bool:
    actual_code = actual.casefold().replace("_", "-")
    requested_code = requested.casefold().replace("_", "-")
    return (
        actual_code == requested_code
        or actual_code.startswith(f"{requested_code}-")
        or actual_code.endswith(f"-{requested_code}")
        or f"-{requested_code}-" in actual_code
    )


def _preferred(tracks: list[SubtitleTrack]) -> SubtitleTrack | None:
    for kind in (TrackKind.MANUAL, TrackKind.AUTOMATIC):
        match = next((track for track in tracks if track.kind == kind), None)
        if match is not None:
            return match
    return None


def select_subtitle(part: VideoPart, language: str | None = None) -> SubtitleTrack | None:
    tracks = part.tracks
    if not tracks:
        return None

    available = ", ".join(dict.fromkeys(track.language for track in tracks))
    if language:
        matching = [track for track in tracks if language_matches(track.language, language)]
        selected = _preferred(matching)
        if selected is None:
            raise SubtitleSelectionError(
                f"没有找到语言为 {language!r} 的字幕；可用语言：{available}",
                code="LANGUAGE_NOT_FOUND",
            )
        return selected

    chinese = _preferred([track for track in tracks if language_matches(track.language, "zh")])
    if chinese is not None:
        return chinese

    if len(tracks) == 1:
        return tracks[0]

    raise SubtitleSelectionError(
        f"存在多个非中文字幕，请使用 --lang 明确选择；可用语言：{available}",
        code="AMBIGUOUS_SUBTITLE",
    )
