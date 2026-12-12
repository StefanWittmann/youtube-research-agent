"""Transkript über youtube-transcript-api. Kein Schlüssel; YouTube sperrt hier nach IP-Adresse."""

from __future__ import annotations

from datetime import UTC, datetime

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound, RequestBlocked, TranscriptsDisabled

from ..schemas import Transcript, TranscriptSegment
from ..store import Store
from .limits import LimitGuard


def _is_block(e: Exception) -> bool:
    return isinstance(e, RequestBlocked)  # IpBlocked (auch bei HTTP 429) ist eine Unterklasse


def fetch_transcript(vid: str, store: Store, guard: LimitGuard, api=None) -> Transcript | None:
    """Transkript aus der Ablage, sonst von YouTube. None, wenn es keines gibt oder Transkripte abgeschaltet sind."""
    if cached := store.load_transcript(vid):
        return cached
    if store.no_transcript(vid):
        return None
    api = api or YouTubeTranscriptApi()
    languages = list(guard.settings.transcript_languages)

    def wanted():
        guard.throttle("transcript")
        return api.fetch(vid, languages=languages)

    def first_available():
        guard.throttle("transcript")
        first = next(iter(api.list(vid)), None)
        return first.fetch() if first is not None else None

    try:
        try:
            fetched = guard.run_ip_guarded(wanted, _is_block)
        except NoTranscriptFound:  # keine der gewünschten Sprachen: das erste verfügbare nehmen
            fetched = guard.run_ip_guarded(first_available, _is_block)
    except TranscriptsDisabled:
        fetched = None
    if fetched is None:
        store.mark_no_transcript(vid)
        return None
    transcript = Transcript(
        video_id=vid,
        language=fetched.language_code,
        generated=fetched.is_generated,
        segments=[TranscriptSegment(start=s.start, text=s.text) for s in fetched.snippets],
        fetched_at=datetime.now(UTC),
    )
    store.save_transcript(transcript)
    return transcript
