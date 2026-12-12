"""Abholer und LimitGuard. Alles mit Attrappen: keine Netz-Abrufe, keine echten Pausen."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import requests
from youtube_transcript_api._errors import IpBlocked as LibIpBlocked
from youtube_transcript_api._errors import NoTranscriptFound, RequestBlocked, TranscriptsDisabled

from ytagent.config import Settings
from ytagent.schemas import Video
from ytagent.store import Store
from ytagent.youtube.comments import estimate_units, fetch_comments
from ytagent.youtube.limits import IpBlocked, LimitGuard, QuotaExceeded, QuotaStop
from ytagent.youtube.meta import fetch_video
from ytagent.youtube.transcript import fetch_transcript

VID = "abcdefghijk"
KEY = "geheimer-schluessel"
T0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


class Clock:
    """Gefälschte Uhr: sleep stellt nur die Zeit vor."""

    def __init__(self, start: datetime = T0):
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += timedelta(seconds=seconds)


class Response:
    def __init__(self, data: dict, status: int = 200):
        self.status_code, self._data = status, data

    def json(self) -> dict:
        return self._data


def error(reason: str, status: int = 403) -> Response:
    return Response({"error": {"code": status, "message": reason, "errors": [{"reason": reason}]}}, status)


class Session:
    """Gefälschte Session: handler(resource, params) liefert die Antwort; alle Abrufe werden mitgeschrieben."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        resource = url.rsplit("/", 1)[1]
        self.calls.append((resource, dict(params)))
        result = self.handler(resource, params)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def make_guard(store, clock, on_ip_block=None, **settings):
    s = Settings(data_dir=store.root, youtube_api_key=KEY, **settings)
    return LimitGuard(store, s, on_ip_block=on_ip_block, sleep=clock.sleep, now=clock.now)


@pytest.fixture
def guard(store, clock):
    return make_guard(store, clock)


def video(comment_count: int = 3) -> Video:
    return Video(id=VID, title="T", channel="Kanal", channel_id="UCowner", published_at=T0,
                 comment_count=comment_count, fetched_at=T0)


def item(cid: str, author: str = "UCx", text: str = "Text") -> dict:
    return {"id": cid, "snippet": {"textDisplay": text, "likeCount": 2, "publishedAt": "2026-12-01T10:00:00Z",
                                   "authorDisplayName": "Name", "authorChannelId": {"value": author}}}


def thread(cid: str, total: int = 0, replies: list[dict] | None = None, author: str = "UCx") -> dict:
    t = {"snippet": {"topLevelComment": item(cid, author), "totalReplyCount": total}}
    if replies:
        t["replies"] = {"comments": replies}
    return t


# -- LimitGuard ----------------------------------------------------------------------------------------------------
def test_spend_bucht_und_stoppt_an_der_schwelle(store, clock):
    guard = make_guard(store, clock, quota_per_day=10, quota_stop_share=0.8)
    guard.spend(8)
    assert guard.status()["used"] == 8
    with pytest.raises(QuotaStop):
        guard.spend(1)
    assert guard.status()["used"] == 8  # nichts gebucht
    guard.spend(1, allow_over=True)
    status = guard.status()
    assert (status["used"], status["limit"], status["stop_at"]) == (9, 10, 8)
    assert store.read_json("budget.json", {})["days"] == {"2026-12-09": 9}


def test_tageswechsel_nach_pazifik_zeit(store, clock):
    guard = make_guard(store, clock)
    clock.t = datetime(2026, 12, 10, 7, 59, tzinfo=UTC)  # 23:59 am 9.12. in Los Angeles
    guard.spend(5)
    assert guard.status()["day"] == "2026-12-09"
    clock.t = datetime(2026, 12, 10, 8, 1, tzinfo=UTC)  # 00:01 am 10.12. in Los Angeles
    assert guard.status()["used"] == 0
    guard.spend(2)
    assert store.read_json("budget.json", {})["days"] == {"2026-12-09": 5, "2026-12-10": 2}


def test_drosselung_wartet(guard, clock):
    guard.throttle("api")
    assert clock.sleeps == []  # erster Abruf wartet nicht
    guard.throttle("api")
    assert len(clock.sleeps) == 1 and 0.3 <= clock.sleeps[0] <= 0.6
    guard.throttle("transcript")
    assert len(clock.sleeps) == 1  # andere Art, eigener Abstand
    clock.t += timedelta(seconds=2)
    guard.throttle("transcript")
    assert 3.0 <= clock.sleeps[1] <= 8.0  # 5 bis 10 s abzüglich der vergangenen 2 s
    clock.t += timedelta(seconds=60)
    guard.throttle("api")
    assert len(clock.sleeps) == 2  # Abstand längst vorbei
    with pytest.raises(ValueError):
        guard.throttle("anders")


def test_ip_sperre_pausen_dann_neue_ip_dann_erfolg(store, clock):
    reconnects = []
    guard = make_guard(store, clock, on_ip_block=lambda: reconnects.append(1) or True)
    tries = []

    def call():
        tries.append(1)
        if len(tries) <= 4:  # erster Versuch und nach allen drei Pausen gesperrt
            raise RequestBlocked(VID)
        return "ok"

    assert guard.run_ip_guarded(call, lambda e: isinstance(e, RequestBlocked)) == "ok"
    assert clock.sleeps == [60, 300, 900]
    assert len(reconnects) == 1 and len(tries) == 5
    assert guard.status()["last_block"] == T0.isoformat()


def test_ip_sperre_endet_nach_einer_pause(guard, clock):
    results = iter([RequestBlocked(VID), "ok"])

    def call():
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r

    assert guard.run_ip_guarded(call, lambda e: isinstance(e, RequestBlocked)) == "ok"
    assert clock.sleeps == [60]


@pytest.mark.parametrize("new_ip", [True, False, None])
def test_ip_sperre_bleibt(store, clock, new_ip):
    reconnects = []
    on_ip_block = None if new_ip is None else lambda: reconnects.append(1) or new_ip
    guard = make_guard(store, clock, on_ip_block=on_ip_block)
    tries = []

    def call():
        tries.append(1)
        raise RequestBlocked(VID)

    with pytest.raises(IpBlocked):
        guard.run_ip_guarded(call, lambda e: isinstance(e, RequestBlocked))
    assert clock.sleeps == [60, 300, 900]
    assert len(reconnects) == (0 if new_ip is None else 1)  # höchstens eine Neuverbindung
    assert len(tries) == (5 if new_ip else 4)  # letzter Versuch nur mit neuer IP


def test_anderer_fehler_geht_durch(guard, clock):
    def call():
        raise KeyError("x")

    with pytest.raises(KeyError):
        guard.run_ip_guarded(call, lambda e: isinstance(e, RequestBlocked))
    assert clock.sleeps == [] and guard.status()["last_block"] is None


# -- Metadaten -----------------------------------------------------------------------------------------------------
META = {"items": [{"snippet": {"title": "Titel", "channelTitle": "Kanal", "channelId": "UCowner",
                               "publishedAt": "2026-11-01T08:00:00Z", "defaultAudioLanguage": "de",
                               "description": "0:00 Einstieg"},
                   "contentDetails": {"duration": "PT12M26S"},
                   "statistics": {"viewCount": "1000", "commentCount": "42"}}]}


def test_metadaten_zweiter_aufruf_ohne_netz(store, guard):
    session = Session(lambda resource, params: Response(META))
    v = fetch_video(VID, store, guard, session)
    assert (v.title, v.channel_id, v.duration, v.language, v.view_count, v.comment_count) == (
        "Titel", "UCowner", "PT12M26S", "de", 1000, 42)
    assert session.calls == [("videos", {"part": "snippet,statistics,contentDetails", "id": VID, "key": KEY})]
    assert fetch_video(VID, store, guard, session) == v
    assert len(session.calls) == 1 and guard.status()["used"] == 1
    fetch_video(VID, store, guard, session, force=True)
    assert len(session.calls) == 2 and guard.status()["used"] == 2


def test_metadaten_ohne_beschreibung_in_der_ablage_werden_einmal_nachgeholt(store, guard):
    session = Session(lambda resource, params: Response(META))
    old = fetch_video(VID, store, guard, session).model_copy(update={"description": None})
    store.save_video(old)  # so liegen Videos von vor dem 10.12.2026 in der Ablage
    assert fetch_video(VID, store, guard, session).description == "0:00 Einstieg"
    fetch_video(VID, store, guard, session)
    assert len(session.calls) == 2 and guard.status()["used"] == 2


def test_metadaten_video_fehlt(store, guard):
    with pytest.raises(LookupError):
        fetch_video(VID, store, guard, Session(lambda resource, params: Response({"items": []})))


def test_schluessel_steht_nicht_in_fehlern(store, guard):
    leak = requests.ConnectionError(f"Max retries exceeded with url: /youtube/v3/videos?key={KEY}")
    with pytest.raises(RuntimeError) as e:
        fetch_video(VID, store, guard, Session(lambda resource, params: leak))
    assert KEY not in str(e.value) and e.value.__cause__ is None
    bad = Response({"error": {"message": f"API key not valid: {KEY}", "errors": [{"reason": "badRequest"}]}}, 400)
    with pytest.raises(RuntimeError) as e:
        fetch_video(VID, store, guard, Session(lambda resource, params: bad))
    assert KEY not in str(e.value) and "badRequest" in str(e.value)


# -- Kommentare ----------------------------------------------------------------------------------------------------
def two_pages(resource, params):
    if params.get("pageToken") == "P2":
        return Response({"items": [thread("c3")]})
    return Response({"items": [thread("c1", author="UCowner"), thread("c2", 1, [item("c2.r1")])], "nextPageToken": "P2"})


def test_voranschlag():
    assert estimate_units(video(0)) == 1
    assert estimate_units(video(100)) == 1 + 2
    assert estimate_units(video(1001)) == 11 + 21


def test_kommentare_holen_und_zweiter_aufruf_ohne_netz(store, guard):
    session = Session(two_pages)
    comments = fetch_comments(VID, store, guard, video(), session)
    assert [c.id for c in comments] == ["c1", "c2", "c2.r1", "c3"]
    assert [c.is_owner for c in comments] == [True, False, False, False]
    assert comments[1].reply_count == 1 and comments[2].parent_id == "c2" and comments[0].likes == 2
    first = session.calls[0][1]
    assert {k: first[k] for k in ("part", "videoId", "maxResults", "textFormat", "order")} == {
        "part": "snippet,replies", "videoId": VID, "maxResults": 100, "textFormat": "plainText", "order": "time"}
    assert "pageToken" not in first and session.calls[1][1]["pageToken"] == "P2"
    state = store.load_comment_state(VID)
    assert state.complete and state.pages == 2 and guard.status()["used"] == 2

    assert fetch_comments(VID, store, guard, video(), session) == comments
    assert len(session.calls) == 2 and guard.status()["used"] == 2  # kein Netz, keine Einheit


def test_kommentare_fortsetzen_nach_abbruch(store, guard):
    def broken(resource, params):
        return error("backendError", 500) if params.get("pageToken") == "P2" else two_pages(resource, params)

    with pytest.raises(RuntimeError):
        fetch_comments(VID, store, guard, video(), Session(broken))
    state = store.load_comment_state(VID)
    assert (state.next_page_token, state.pages, state.complete) == ("P2", 1, False)
    assert [c.id for c in store.load_comments(VID)] == ["c1", "c2", "c2.r1"]  # Seite 1 liegt schon in der Ablage

    session = Session(two_pages)
    comments = fetch_comments(VID, store, guard, video(), session)
    assert [params.get("pageToken") for _, params in session.calls] == ["P2"]  # Seite 1 wird nicht noch einmal geholt
    assert [c.id for c in comments] == ["c1", "c2", "c2.r1", "c3"]
    assert store.load_comment_state(VID).complete


def test_antworten_nachladen(store, guard):
    def handler(resource, params):
        if resource == "commentThreads":
            return Response({"items": [thread("c1", 3, [item("c1.r3")]), thread("c2", 1, [item("c2.r1")])]})
        assert params["parentId"] == "c1" and params["maxResults"] == 100 and params["textFormat"] == "plainText"
        if params.get("pageToken") == "R2":
            return Response({"items": [item("c1.r3", author="UCowner")]})
        return Response({"items": [item("c1.r1"), item("c1.r2")], "nextPageToken": "R2"})

    session = Session(handler)
    comments = fetch_comments(VID, store, guard, video(), session)
    assert [c.id for c in comments] == ["c1", "c1.r1", "c1.r2", "c1.r3", "c2", "c2.r1"]
    assert all(c.parent_id == "c1" for c in comments[1:4]) and comments[3].is_owner
    assert [r for r, _ in session.calls] == ["commentThreads", "comments", "comments"]  # c2 braucht keinen Abruf
    assert guard.status()["used"] == 3  # jeder Abruf eine Einheit


def test_quota_exceeded_laesst_stand_stehen(store, guard):
    def handler(resource, params):
        return error("quotaExceeded") if params.get("pageToken") == "P2" else two_pages(resource, params)

    with pytest.raises(QuotaExceeded) as e:
        fetch_comments(VID, store, guard, video(), Session(handler))
    assert KEY not in str(e.value)
    state = store.load_comment_state(VID)
    assert (state.next_page_token, state.pages, state.complete) == ("P2", 1, False)
    assert len(store.load_comments(VID)) == 3


def test_comments_disabled(store, guard):
    session = Session(lambda resource, params: error("commentsDisabled"))
    assert fetch_comments(VID, store, guard, video(), session) == []
    state = store.load_comment_state(VID)
    assert state.disabled and not state.complete
    assert fetch_comments(VID, store, guard, video(), session) == []
    assert len(session.calls) == 1  # zweiter Aufruf fragt nicht noch einmal


def test_quota_stop_vor_dem_abruf(store, clock):
    guard = make_guard(store, clock, quota_per_day=10, quota_stop_share=0.1)  # Schwelle: 1 Einheit
    session = Session(two_pages)
    with pytest.raises(QuotaStop):
        fetch_comments(VID, store, guard, video(), session)
    assert len(session.calls) == 1  # Seite 2 geht nicht mehr raus
    assert store.load_comment_state(VID).next_page_token == "P2"


def test_kommentare_holen_metadaten_selbst_und_drosseln(store, guard, clock):
    def handler(resource, params):
        return Response(META) if resource == "videos" else two_pages(resource, params)

    session = Session(handler)
    comments = fetch_comments(VID, store, guard, session=session)
    assert [r for r, _ in session.calls] == ["videos", "commentThreads", "commentThreads"]
    assert comments[0].is_owner
    assert len(clock.sleeps) == 2 and all(0.3 <= s <= 0.6 for s in clock.sleeps)


# -- Transkript ----------------------------------------------------------------------------------------------------
def fetched(language: str = "de", generated: bool = False):
    snippets = [SimpleNamespace(start=0.0, text="Hallo", duration=1.0), SimpleNamespace(start=1.5, text="Welt", duration=1.0)]
    return SimpleNamespace(language_code=language, is_generated=generated, snippets=snippets)


class TranscriptApi:
    """Gefälschte Transcript-API: results werden der Reihe nach geliefert oder geworfen."""

    def __init__(self, results, available=()):
        self.results, self.available = list(results), list(available)
        self.fetches: list[tuple[str, list[str]]] = []
        self.lists = 0

    def fetch(self, vid, languages=("en",)):
        self.fetches.append((vid, languages))
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def list(self, vid):
        self.lists += 1
        return iter(self.available)


def test_transkript_zweiter_aufruf_ohne_netz(store, guard):
    api = TranscriptApi([fetched()])
    t = fetch_transcript(VID, store, guard, api)
    assert (t.language, t.generated, t.text) == ("de", False, "Hallo Welt")
    assert t.segments[1].start == 1.5 and api.fetches == [(VID, ["de", "en"])]
    assert fetch_transcript(VID, store, guard, api) == t
    assert len(api.fetches) == 1


def test_transkript_erstes_verfuegbares(store, guard, clock):
    other = SimpleNamespace(fetch=lambda: fetched("fr", True))
    api = TranscriptApi([NoTranscriptFound(VID, ["de", "en"], "")], available=[other])
    t = fetch_transcript(VID, store, guard, api)
    assert (t.language, t.generated) == ("fr", True) and api.lists == 1
    assert len(clock.sleeps) == 1 and 5.0 <= clock.sleeps[0] <= 10.0  # zweiter Abruf gedrosselt


def test_transkript_fehlt(store, guard):
    assert fetch_transcript(VID, store, guard, TranscriptApi([TranscriptsDisabled(VID)])) is None
    assert fetch_transcript(VID, store, guard, TranscriptApi([NoTranscriptFound(VID, ["de", "en"], "")])) is None
    assert store.load_transcript(VID) is None


def test_transkript_ip_sperre_dann_erfolg(store, clock):
    reconnects = []
    guard = make_guard(store, clock, on_ip_block=lambda: reconnects.append(1) or True)
    api = TranscriptApi([LibIpBlocked(VID), RequestBlocked(VID), LibIpBlocked(VID), LibIpBlocked(VID), fetched()])
    assert fetch_transcript(VID, store, guard, api).text == "Hallo Welt"
    assert [s for s in clock.sleeps if s >= 60] == [60, 300, 900]
    assert len(reconnects) == 1 and len(api.fetches) == 5


def test_transkript_ip_sperre_bleibt(store, guard):
    with pytest.raises(IpBlocked):
        fetch_transcript(VID, store, guard, TranscriptApi([LibIpBlocked(VID)] * 4))
    assert store.load_transcript(VID) is None
