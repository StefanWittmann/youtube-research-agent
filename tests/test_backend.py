"""Tests für Kette, Aufträge, Gesprächs-Agent, Backend und Terminal-Chat. Kein echtes Modell (FunctionModel),
kein Netz (TestClient, Fakes). Alle Testdaten sind erfunden."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pydantic_ai.models
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from ytagent import chat_client, config, pipeline
from ytagent.agents import chat
from ytagent.api.app import create_app
from ytagent.api.jobs import JobManager
from ytagent.schemas import (
    Analysis, Answered, Category, Comment, CommentState, Label, LabelSource, Quote, Summary, Topic, Transcript,
    TranscriptSegment, Video,
)
from ytagent.store import Store
from ytagent.youtube.limits import IpBlocked, QuotaStop

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

NOW = datetime(2026, 12, 9, tzinfo=UTC)
VID = "abcdefghijk"


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("make_model darf im Test nicht aufgerufen werden")

    monkeypatch.setattr(config, "make_model", fail)
    monkeypatch.setattr(config, "model_settings", lambda *a, **k: {"temperature": 0.0})


@pytest.fixture
def store(tmp_path) -> Store:
    s = Store(tmp_path)
    s.save_video(Video(id=VID, title="Brot backen ohne Hefe", channel="Backkanal", channel_id="UC1",
                       published_at=NOW, comment_count=4, fetched_at=NOW))
    s.save_transcript(Transcript(video_id=VID, language="de", generated=False, fetched_at=NOW,
                                 segments=[TranscriptSegment(start=0, text="Der Teig ruht zwölf Stunden.")]))
    cs = [Comment(id=f"Ugx{i:04d}", video_id=VID, author=f"@Autorin{i}", author_channel_id=f"UCa{i}", text=t,
                  likes=l, published_at=NOW + timedelta(minutes=i))
          for i, (t, l) in enumerate([("Geht das auch mit Dinkel?", 7), ("Wie lange hält das Brot?", 2),
                                      ("Danke, tolles Video!", 9), ("Bitte ein Video zu Sauerteig.", 4)], 1)]
    s.append_comments(VID, cs)
    s.save_comment_state(CommentState(video_id=VID, complete=True))
    cats = [Category.FRAGE, Category.FRAGE, Category.DANK_LOB, Category.THEMENWUNSCH]
    s.append_labels(VID, [Label(comment_id=c.id, category=k, source=LabelSource.MODELL) for c, k in zip(cs, cats)])
    s.save_summary(Summary(video_id=VID, summary="Das Video zeigt Brot ohne Hefe.", key_points=["Lange Teigruhe"],
                           created_at=NOW))
    q = Quote(comment_id="Ugx0001", text="Geht das auch mit Dinkel?", likes=7, url="https://example.invalid/1")
    s.save_analysis(Analysis(video_id=VID, created_at=NOW, question_topics=[
        Topic(title="Andere Mehlsorten", comment_ids=["Ugx0001"], count=1, likes=7, answered=Answered.NEIN,
              answer_note="Das Video nennt nur Weizen.", quotes=[q])],
        wish_topics=[Topic(title="Sauerteig", comment_ids=["Ugx0004"], count=1, likes=4)]))
    return s


class Jobs(JobManager):
    """Auftragsverwaltung mit einem Läufer, der nichts abholt."""

    def __init__(self, store, runner=None):
        self.ran: list[str] = []

        def run(vid, progress):
            progress("abholen", "Test")
            self.ran.append(vid)
            return {"video": "Test"}

        super().__init__(store, config.Settings(data_dir=store.root), runner=runner or run)


def tool_model(tool: str | None, args: dict | None = None, answer: str = "Fertig."):
    """Modell, das erst ein Werkzeug ruft (falls genannt) und dann aus dessen Rückgabe antwortet."""
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        seen.append(messages)
        returns = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]
        if tool and not returns:
            yield {0: DeltaToolCall(name=tool, json_args=json.dumps(args or {}), tool_call_id="c1")}
            return
        for piece in (answer[:3], answer[3:]):
            yield piece

    model = FunctionModel(stream_function=stream)
    model.seen = seen
    return model


def tool_result(model) -> object:
    part = [p for m in model.seen[-1] if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)][-1]
    return part.content


def client(store, model, jobs=None) -> TestClient:
    return TestClient(create_app(store, config.Settings(data_dir=store.root), jobs or Jobs(store), model=model))


def ask(c: TestClient, text: str, **extra) -> dict:
    r = c.post("/v1/chat/completions", json={"model": "ytagent", "messages": [{"role": "user", "content": text}], **extra})
    assert r.status_code == 200, r.text
    return r.json()


# --- Chat, OpenAI-kompatibel ---

def test_chat_antwort_im_openai_format(store):
    body = ask(client(store, tool_model(None, answer="Guten Tag.")), "Hallo")
    assert body["object"] == "chat.completion" and body["model"] == "ytagent"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Guten Tag."}
    assert body["choices"][0]["finish_reason"] == "stop" and "total_tokens" in body["usage"]


def test_chat_strom_in_stuecken_mit_done(store):
    c = client(store, tool_model("statistik", {"video": VID}, answer="Vier Kommentare."))
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Zahlen?"}], "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [l[6:] for l in r.text.splitlines() if l.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(l) for l in lines[:-1]]
    assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks) == "Vier Kommentare."
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_models_liste(store):
    assert client(store, None).get("/v1/models").json()["data"][0]["id"] == "ytagent"


def test_verlauf_des_clients_geht_ans_modell(store):
    model = tool_model(None)
    c = client(store, model)
    c.post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "Sei kurz."}, {"role": "user", "content": "Erste Frage"},
        {"role": "assistant", "content": "Erste Antwort"},
        {"role": "user", "content": [{"type": "text", "text": "Zweite Frage"}]}]})
    parts = [p for m in model.seen[0] if isinstance(m, ModelRequest) for p in m.parts]
    assert [p.content for p in parts if isinstance(p, UserPromptPart)] == ["Erste Frage", "Zweite Frage"]
    assert [p.content for p in parts if isinstance(p, SystemPromptPart)] == ["Sei kurz."]


def test_chat_ohne_nutzer_nachricht_ist_400(store):
    r = client(store, tool_model(None)).post("/v1/chat/completions", json={"messages": [{"role": "system", "content": "x"}]})
    assert r.status_code == 400


def test_modell_fehler_wird_502_und_im_strom_ein_fehler_ereignis(store):
    async def broken(messages, info):
        raise RuntimeError("Modell-Server weg")
        yield ""

    c = client(store, FunctionModel(stream_function=broken))
    body = {"messages": [{"role": "user", "content": "Hallo"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 502
    r = c.post("/v1/chat/completions", json={**body, "stream": True})
    lines = [l[6:] for l in r.text.splitlines() if l.startswith("data: ")]
    assert "Modell-Server weg" in json.loads(lines[-2])["error"]["message"] and lines[-1] == "[DONE]"


def test_text_vor_dem_werkzeug_wird_abgesetzt(store):
    async def stream(messages, info):
        if not any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            yield "Ich sehe nach."
            yield {1: DeltaToolCall(name="videos_auflisten", json_args="{}", tool_call_id="c1")}
        else:
            yield "Ein Video."

    body = ask(client(store, FunctionModel(stream_function=stream)), "Was liegt vor?")
    assert body["choices"][0]["message"]["content"] == "Ich sehe nach.\n\nEin Video."


# --- Werkzeuge des Gesprächs-Agenten ---

def test_werkzeug_statistik_zahlen_aus_code(store):
    model = tool_model("statistik", {"video": "brot backen"})  # Teil des Titels genügt
    ask(client(store, model), "Wie viele Fragen?")
    out = tool_result(model)
    assert out["kommentare"] == 4 and out["dank_lob_nicht_beruecksichtigt"] == 1
    assert out["je_kategorie"]["frage"]["anzahl"] == 2 and out["inhalt_fragen_beitraege_themenwuensche"] == 3


def test_werkzeug_fragen_themen_und_wuensche(store):
    model = tool_model("fragen_themen", {"video": VID})
    ask(client(store, model), "Offene Fragen?")
    assert tool_result(model) == [{"thema": "Andere Mehlsorten", "anzahl": 1, "likes": 7,
                                   "vom_video_beantwortet": "nein", "begruendung": "Das Video nennt nur Weizen.",
                                   "beispiele": ["Geht das auch mit Dinkel?"]}]
    model = tool_model("themenwuensche", {"video": VID})
    ask(client(store, model), "Wünsche?")
    assert tool_result(model)[0]["thema"] == "Sauerteig"


def test_werkzeug_kommentare_ohne_namen(store):
    model = tool_model("kommentare", {"video": VID, "kategorie": "frage", "anzahl": 1})
    ask(client(store, model), "Zeig Fragen")
    out = tool_result(model)
    assert out["gesamt"] == 2 and [k["text"] for k in out["kommentare"]] == ["Geht das auch mit Dinkel?"]
    assert "Autorin" not in json.dumps(out) and "UCa" not in json.dumps(out)


def test_werkzeug_unbekanntes_video_nennt_die_ablage(store):
    model = tool_model("zusammenfassung", {"video": "gibt es nicht"})
    ask(client(store, model), "Fasse zusammen")
    out = tool_result(model)
    assert "fehler" in out and out["abgelegt"][0]["id"] == VID


def test_werkzeug_video_auswerten_startet_auftrag(store):
    jobs = Jobs(store)
    model = tool_model("video_auswerten", {"adresse": "https://www.youtube.com/watch?v=ZZZZZZZZZZZ"})
    ask(client(store, model, jobs), "Werte das aus")
    assert tool_result(model)["auftrag"] == 1 and tool_result(model)["video_id"] == "ZZZZZZZZZZZ"
    jobs.wait()
    assert jobs.ran == ["ZZZZZZZZZZZ"] and jobs.get(1).status == "fertig"
    model = tool_model("video_auswerten", {"adresse": "kein video"})
    ask(client(store, model, jobs), "Werte das aus")
    assert "fehler" in tool_result(model) and len(jobs.list()) == 1


# --- Aufträge ---

def test_auftraege_nacheinander_und_kein_doppelter(store):
    import threading

    gate, order = threading.Event(), []

    def run(vid, progress):
        gate.wait(5)
        order.append(vid)
        return {}

    jobs = Jobs(store, runner=run)
    a, b, again = jobs.submit("AAAAAAAAAAA"), jobs.submit("BBBBBBBBBBB"), jobs.submit("AAAAAAAAAAA")
    assert again.id == a.id and len(jobs.list()) == 2 and b.status == "wartet"
    gate.set()
    jobs.wait()
    assert order == ["AAAAAAAAAAA", "BBBBBBBBBBB"] and {j.status for j in jobs.list()} == {"fertig"}


@pytest.mark.parametrize("exc,status", [(QuotaStop("80 %"), "angehalten"), (IpBlocked("gesperrt"), "angehalten"),
                                         (RuntimeError("kaputt"), "fehler")])
def test_auftrag_haelt_an_oder_meldet_fehler(store, exc, status):
    def run(vid, progress):
        raise exc

    jobs = Jobs(store, runner=run)
    jobs.submit(VID)
    jobs.wait()
    job = jobs.get(1)
    assert job.status == status and job.message and job.finished_at
    jobs.submit(VID)  # der Arbeiter läuft nach einem Fehler weiter
    jobs.wait()
    assert jobs.get(2).status == status


# --- Kette ---

def test_kette_ohne_modell_nutzt_die_ablage(store, monkeypatch):
    monkeypatch.setattr(pipeline, "fetch_video", lambda vid, s, g: s.load_video(vid))
    monkeypatch.setattr(pipeline, "fetch_transcript", lambda vid, s, g: s.load_transcript(vid))
    monkeypatch.setattr(pipeline, "fetch_comments", lambda vid, s, g, video=None: s.load_comments(vid))
    stages = []
    out = pipeline.run_pipeline(VID, store, guard=None, progress=lambda st, t: stages.append(st), use_model=False)
    assert stages == ["abholen", "bericht"]
    assert out == {"video": "Brot backen ohne Hefe", "kommentare": 4, "ohne_einordnung": 0, "transkript": True,
                   "zusammenfassung": True, "analyse": True}
    report = store.path(VID, "report.md").read_text(encoding="utf-8")
    assert "Andere Mehlsorten" in report and "Autorin" not in report


# --- übrige Endpunkte ---

def test_endpunkte_aus_der_ablage(store):
    c = client(store, None)
    assert c.get("/health").json()["ablage"]["videos"] == 1
    assert [v["id"] for v in c.get("/videos").json()] == [VID]
    assert c.get(f"/videos/{VID}/summary").json()["summary"] == "Das Video zeigt Brot ohne Hefe."
    assert c.get(f"/videos/{VID}/stats").json()["comments_total"] == 4
    assert c.get(f"/videos/{VID}/analysis").json()["question_topics"][0]["title"] == "Andere Mehlsorten"
    assert c.get(f"/videos/{VID}/report").status_code == 404  # noch kein Bericht geschrieben
    assert c.get("/videos/ZZZZZZZZZZZ/stats").status_code == 404
    assert c.get("/limits").json()["used"] == 0


def test_kommentare_endpunkt_ohne_namen(store):
    c = client(store, None)
    body = c.get(f"/videos/{VID}/comments", params={"category": "frage", "limit": 1, "offset": 1}).json()
    assert body["total"] == 2 and [k["text"] for k in body["comments"]] == ["Wie lange hält das Brot?"]
    everything = c.get(f"/videos/{VID}/comments").text
    assert "Autorin" not in everything and "UCa" not in everything and "author" not in everything


def test_videos_und_jobs_endpunkt(store):
    jobs = Jobs(store)
    c = client(store, None, jobs)
    job = c.post("/videos", json={"url": "https://youtu.be/ZZZZZZZZZZZ"}).json()
    assert job["id"] == 1 and job["video_id"] == "ZZZZZZZZZZZ"
    jobs.wait()
    assert c.get("/jobs/1").json()["status"] == "fertig" and len(c.get("/jobs").json()) == 1
    assert c.get("/jobs/9").status_code == 404 and c.post("/videos", json={"url": "nichts"}).status_code == 400


# --- Terminal-Chat ---

def test_terminal_chat_haelt_den_verlauf(store):
    model = tool_model(None, answer="Antwort.")
    c = client(store, model)

    class Session:  # leitet die Anfragen des Chats an den TestClient
        def post(self, url, json, stream, timeout):
            r = c.post(url.replace("http://backend", ""), json=json)
            r.iter_lines = lambda: iter(r.text.splitlines())
            return r

        def get(self, url, timeout=None):
            return c.get(url.replace("http://backend", ""))

    inputs = iter(["Erste Frage", "", "Zweite Frage", "/neu", "Dritte Frage", "/ende"])
    out: list[str] = []
    chat_client.loop("http://backend", read=lambda prompt: next(inputs), write=out.append, session=Session())
    assert "".join(out).count("Agent: Antwort.") == 3 and "Neues Gespräch." in "".join(out)
    assert [len(m) for m in model.seen] == [1, 3, 1]  # der Verlauf wächst und beginnt nach /neu von vorn


def test_werkzeug_bericht_geht_woertlich_an_den_nutzer(store):
    model = tool_model("bericht", {"video": "brot backen"}, answer="Hier ist der Bericht.")
    text = ask(client(store, model), "Zeig mir den Bericht")["choices"][0]["message"]["content"]
    assert "## Zahlen" in text and text.endswith("\n\nHier ist der Bericht.")
    assert "## Zahlen" not in tool_result(model)  # das Modell bekommt den Bericht nicht, nur den Hinweis
    for name in ("Autorin",):
        assert name not in text


def test_werkzeug_bericht_ohne_kommentare(store, tmp_path):
    model = tool_model("bericht", {"video": "gibt es nicht"})
    text = ask(client(store, model), "Bericht?")["choices"][0]["message"]["content"]
    assert text == "Fertig." and "## Zahlen" not in text


def keyed(store, model=None) -> TestClient:
    s = config.Settings(data_dir=store.root, api_key="geheim-abc")
    return TestClient(create_app(store, s, Jobs(store), model=model))


def test_mit_schluessel_braucht_jede_anfrage_das_token(store):
    c = keyed(store, tool_model(None, answer="Antwort."))
    body = {"model": "ytagent", "messages": [{"role": "user", "content": "Hallo"}]}
    for headers in ({}, {"Authorization": "Bearer falsch"}, {"Authorization": "geheim-abc"}, {"Authorization": "Basic geheim-abc"}):
        for r in (c.get("/videos", headers=headers), c.post("/v1/chat/completions", json=body, headers=headers),
                  c.get("/v1/models", headers=headers), c.post(f"/videos/{VID}/mail", headers=headers),
                  c.get("/openapi.json", headers=headers)):
            assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
            assert r.headers["www-authenticate"] == "Bearer" and "geheim-abc" not in r.text
    ok = {"Authorization": "Bearer geheim-abc"}
    assert c.get("/videos", headers=ok).status_code == 200
    assert c.post("/v1/chat/completions", json=body, headers=ok).json()["choices"][0]["message"]["content"] == "Antwort."
    assert c.get("/health").status_code == 200  # ohne Token


def test_ohne_schluessel_bleibt_das_backend_offen(store):
    assert client(store, tool_model(None)).get("/videos").status_code == 200


@pytest.mark.parametrize(("host", "key", "ok"), [
    ("127.0.0.1", "", True), ("localhost", "", True), ("::1", "", True),
    ("0.0.0.0", "", False), ("192.168.1.5", "", False), ("meinrechner.local", "", False), ("0.0.0.0", "geheim", True),
])
def test_start_auf_fremder_adresse_nur_mit_schluessel(store, host, key, ok):
    from ytagent import cli

    s = config.Settings(data_dir=store.root, api_key=key)
    if ok:
        cli.serve_guard(host, s)
    else:
        with pytest.raises(SystemExit, match="YTAGENT_API_KEY"):
            cli.serve_guard(host, s)


def test_terminal_chat_schickt_den_schluessel_und_meldet_401(store, monkeypatch):
    c = keyed(store, tool_model(None, answer="Antwort."))
    seen: list[str] = []

    class Session:
        def __init__(self):
            self.headers: dict = {}

        def post(self, url, json=None, stream=False, timeout=None):
            seen.append(self.headers.get("Authorization", ""))
            r = c.post(url.replace("http://backend", ""), json=json, headers=self.headers)
            r.iter_lines = lambda: iter(r.text.splitlines())
            return r

        def get(self, url, timeout=None):
            return c.get(url.replace("http://backend", ""), headers=self.headers)

    monkeypatch.setattr(chat_client.requests, "Session", Session)
    for key, expect in (("geheim-abc", "Agent: Antwort."), ("", "verlangt einen Schlüssel")):
        inputs, out = iter(["Hallo", "/ende"]), []
        session = None if key else Session()
        chat_client.loop("http://backend", read=lambda p: next(inputs), write=out.append, session=session, key=key)
        assert expect in "".join(out)
    assert seen == ["Bearer geheim-abc", ""]


MODEL = config.ENDPOINTS["splash"]["model"]


def health(store, probe, **kw):
    s = config.Settings(**{"data_dir": store.root, "youtube_api_key": "k", "endpoint": "splash", **kw})
    return TestClient(create_app(store, s, Jobs(store), probe=probe)), s


def test_health_ok_mit_allen_pruefungen(store):
    c, _ = health(store, lambda url, key: [MODEL])
    r = c.get("/health")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok" and body["probleme"] == []
    assert body["ablage"] == {"ordner": str(store.root), "benutzbar": True, "videos": 1}
    assert body["modell"]["erreichbar"] is True and body["modell"]["modell_gemeldet"] is True
    assert body["youtube"]["schluessel"] is True and body["youtube"]["verbraucht"] == 0
    assert body["mail"]["bereit"] is False and body["schutz"] == {"token": False}
    assert body["auftraege"] == {"läuft": 0, "wartet": 0, "fertig": 0, "angehalten": 0, "fehler": 0}


def test_health_eingeschraenkt_nennt_die_probleme(store):
    def down(url, key):
        raise ConnectionError("aus")

    c, _ = health(store, down, youtube_api_key="")
    r = c.get("/health")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "eingeschränkt" and body["modell"]["erreichbar"] is False
    assert len(body["probleme"]) == 2 and "antwortet nicht" in body["probleme"][0] and "YOUTUBE_API_KEY" in body["probleme"][1]

    c, _ = health(store, lambda url, key: ["anderes-modell"])
    body = c.get("/health").json()
    assert body["status"] == "eingeschränkt" and body["modell"]["modell_gemeldet"] is False
    assert "anderes-modell" in body["probleme"][0]


def test_health_budget_erreicht_und_auftraege_gezaehlt(store):
    (store.root / "budget.json").write_text(json.dumps({"days": {}, "last_block": None}))
    c, s = health(store, lambda url, key: [MODEL], quota_per_day=100)
    from ytagent.youtube.limits import LimitGuard

    guard = LimitGuard(store, s)
    (store.root / "budget.json").write_text(json.dumps({"days": {guard.status()["day"]: 80}, "last_block": None}))
    c.post("/videos", json={"url": VID})
    body = c.get("/health").json()
    assert body["status"] == "eingeschränkt" and "Tagesbudget" in body["probleme"][0]
    assert sum(body["auftraege"].values()) == 1


def test_health_gestoert_ohne_ablage_ist_503(store, tmp_path):
    s = config.Settings(data_dir=tmp_path / "gibt-es-nicht", youtube_api_key="k")
    c = TestClient(create_app(Store(s.data_dir), s, Jobs(store), probe=lambda url, key: [MODEL]))
    r = c.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "gestört" and r.json()["ablage"]["benutzbar"] is False


def test_health_ohne_token_nur_der_status(store):
    c, _ = health(store, lambda url, key: [MODEL], api_key="geheim-abc")
    assert c.get("/health").json() == {"status": "ok"}
    full = c.get("/health", headers={"Authorization": "Bearer geheim-abc"}).json()
    assert full["schutz"] == {"token": True} and "ablage" in full
