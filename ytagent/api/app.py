"""FastAPI-Backend. Der Chat ist OpenAI-kompatibel (/v1/chat/completions, /v1/models), damit der Terminal-Chat
und später ein fertiges Web-UI dieselbe Schnittstelle sprechen. Daneben: Aufträge und Ergebnisse aus der Ablage.

Der Chat ist zustandslos: Der Client schickt den Verlauf jedes Mal mit. Werkzeug-Aufrufe laufen im Backend und
erscheinen nicht im Verlauf. Kommentare gehen ohne Autorennamen hinaus.
"""

from __future__ import annotations

import hmac
import json
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from .. import config  # noqa: E402
from ..agents import chat  # noqa: E402
from ..schemas import Category  # noqa: E402
from ..rules import author_names, strip_mentions  # noqa: E402
from ..stats import compute_stats  # noqa: E402
from ..store import Store, comment_url, video_id  # noqa: E402
from ..youtube.limits import LimitGuard  # noqa: E402
from .. import mail  # noqa: E402
from .health import check as health_check, model_ids  # noqa: E402
from .jobs import JobManager  # noqa: E402

MODEL_ID = "ytagent"


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[dict]
    stream: bool = False


class VideoRequest(BaseModel):
    url: str


def create_app(store: Store | None = None, settings: config.Settings | None = None, jobs: JobManager | None = None,
               model: Any = None, mailer: Callable[[str], str] | None = None,
               probe: Callable[[str, str], list[str]] | None = None) -> FastAPI:
    settings = settings or config.Settings()
    store = store or Store(settings.data_dir)
    jobs = jobs or JobManager(store, settings)
    probe = probe or model_ids
    mailer = mailer or (lambda vid: mail.send_report(store, vid, settings))
    def suche(topic: str, terms: list, criteria: Any = None) -> Any:
        from ..themensuche import Criteria, run_search
        from ..youtube.limits import LimitGuard

        return run_search(topic, terms, LimitGuard(store, settings), criteria or Criteria(), model=model)

    def beobachten() -> Any:
        from ..beobachtung import run_watch
        from ..youtube.limits import LimitGuard

        return run_watch(LimitGuard(store, settings), model=model)

    deps = chat.ChatDeps(store=store, jobs=jobs, settings=settings, mailer=mailer, suche=suche, beobachten=beobachten)
    app = FastAPI(title="YouTube-Research-Agent")

    def authorized(request: Request) -> bool:
        """Wahr ohne gesetzten Schlüssel, sonst nur mit dem richtigen Bearer-Token."""
        if not settings.api_key:
            return True
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), settings.api_key.encode())

    @app.middleware("http")
    async def bearer(request: Request, call_next: Any) -> Any:
        """Mit gesetztem Schlüssel braucht jede Anfrage das Token. /health bleibt offen, nennt ohne Token aber nur
        den Status."""
        if request.url.path != "/health":
            if not authorized(request):
                return JSONResponse(
                    {"error": {"message": "Schlüssel fehlt oder ist falsch. Erwartet: Authorization: Bearer <Schlüssel>.",
                               "type": "invalid_request_error", "code": "invalid_api_key"}},
                    status_code=401, headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    def known(vid: str) -> str:
        try:
            vid = video_id(vid)
        except ValueError:
            raise HTTPException(404, "Keine gültige Video-ID.") from None
        if vid not in store.video_ids():
            raise HTTPException(404, f"Video {vid} liegt nicht in der Ablage.")
        return vid

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        """Zustand: ok | eingeschränkt | gestört, dazu die Probleme in Worten und die Einzelprüfungen. Ohne gültiges
        Token (bei gesetztem Schlüssel) kommt nur der Status. 503 nur bei gestört: Das Backend lebt auch dann, wenn
        das Modell gerade aus ist."""
        state = health_check(store, settings, jobs, probe)
        body = state if authorized(request) else {"status": state["status"]}
        return JSONResponse(body, status_code=503 if state["status"] == "gestört" else 200)

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "ytagent"}]}

    @app.post("/v1/chat/completions")
    async def completions(req: ChatRequest) -> Any:
        try:
            chat.to_history(req.messages)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

        def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
            body = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                body["usage"] = usage
            return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

        def with_total(u: dict) -> dict:
            return {**u, "total_tokens": u["prompt_tokens"] + u["completion_tokens"]}

        if req.stream:
            async def sse():
                yield chunk({"role": "assistant", "content": ""})
                try:
                    async for e in chat.stream(req.messages, deps, model=model):
                        if "text" in e:
                            yield chunk({"content": e["text"]})
                        elif e.get("ende"):
                            yield chunk({}, "stop", with_total(e["usage"]))
                except Exception as e:  # noqa: BLE001 - der Strom läuft schon; der Fehler geht als Ereignis hinaus
                    yield f"data: {json.dumps({'error': {'message': f'{type(e).__name__}: {e}'[:500]}})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        text, usage = "", {"prompt_tokens": 0, "completion_tokens": 0}
        try:
            async for e in chat.stream(req.messages, deps, model=model):
                if "text" in e:
                    text += e["text"]
                elif e.get("ende"):
                    usage = e["usage"]
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Modell-Fehler: {type(e).__name__}: {e}"[:500]) from None
        return {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": with_total(usage)}

    @app.post("/videos")
    def add_video(req: VideoRequest) -> dict:
        try:
            vid = video_id(req.url)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return jobs.submit(vid).model_dump(mode="json")

    @app.get("/mail")
    def mail_state() -> dict:
        """Ob der Versand eingerichtet ist, an wen er geht und ob Aufträge ohne Mensch von selbst senden."""
        return {"bereit": mail.ready(settings), "an": settings.mail_to, "auto": settings.mail_auto,
                "fehlt": mail.missing(settings)}

    @app.post("/videos/{vid}/mail")
    def send_mail(vid: str) -> dict:
        """Sendet den Bericht jetzt. Wer das aufruft, hat entschieden; hier wird nicht mehr gefragt."""
        vid = known(vid)
        try:
            to = mailer(vid)
        except mail.MailError as e:
            raise HTTPException(409, str(e)) from None
        for job in jobs.list():
            if job.video_id == vid and job.status == "fertig" and not job.mail:
                job.mail = f"gesendet an {to}"
        return {"gesendet": True, "an": to}

    @app.get("/videos")
    def list_videos() -> list[dict]:
        return [store.load_video(v).model_dump(mode="json") for v in store.video_ids()]

    @app.get("/jobs")
    def list_jobs() -> list[dict]:
        return [j.model_dump(mode="json") for j in jobs.list()]

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int) -> dict:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, f"Auftrag {job_id} gibt es nicht.")
        return job.model_dump(mode="json")

    @app.get("/videos/{vid}/summary")
    def summary(vid: str) -> dict:
        s = store.load_summary(known(vid))
        if not s:
            raise HTTPException(404, "Noch keine Zusammenfassung.")
        return s.model_dump(mode="json")

    @app.get("/videos/{vid}/analysis")
    def analysis(vid: str) -> dict:
        a = store.load_analysis(known(vid))
        if not a:
            raise HTTPException(404, "Noch keine Analyse.")
        return a.model_dump(mode="json")

    @app.get("/videos/{vid}/stats")
    def stats(vid: str) -> dict:
        vid = known(vid)
        return compute_stats(store.load_video(vid), store.load_comments(vid), store.load_labels(vid)).model_dump(
            mode="json")

    @app.get("/videos/{vid}/report", response_class=PlainTextResponse)
    def report(vid: str) -> str:
        path = store.path(known(vid), "report.md")
        if not path.is_file():
            raise HTTPException(404, "Noch kein Bericht.")
        return path.read_text(encoding="utf-8")

    @app.get("/videos/{vid}/comments")
    def comments(vid: str, category: Category | None = None, offset: int = 0, limit: int = 100) -> dict:
        """Kommentare mit Einordnung, ohne Autorennamen."""
        vid = known(vid)
        labels = store.load_labels(vid)
        every = store.load_comments(vid)
        names = author_names(every)
        rows = [c for c in every
                if category is None or (c.id in labels and labels[c.id].category == category)]
        page = rows[max(0, offset):max(0, offset) + max(1, min(limit, 500))]
        return {"total": len(rows), "offset": offset, "comments": [
            {"id": c.id, "parent_id": c.parent_id, "is_owner": c.is_owner, "text": strip_mentions(c.text, names),
             "likes": c.likes,
             "published_at": c.published_at.isoformat(), "url": comment_url(vid, c.id),
             "category": labels[c.id].category.value if c.id in labels else None} for c in page]}

    @app.get("/beobachtung")
    def watch() -> dict:
        from ..beobachtung import latest

        w = latest(store.root)
        if not w:
            raise HTTPException(404, "Es gibt noch keinen Beobachtungslauf.")
        return w.model_dump(mode="json")

    @app.get("/nacht", response_class=PlainTextResponse)
    def night() -> str:
        from ..nacht import latest_digest

        d = latest_digest(store.root)
        if not d:
            raise HTTPException(404, "Es gibt noch keine Übersicht eines Nachtlaufs.")
        return d[1]

    @app.get("/limits")
    def limits() -> dict:
        return LimitGuard(store, settings).status()

    return app
