"""Chat im Terminal. Spricht die OpenAI-kompatible Schnittstelle des Backends (/v1/chat/completions, Strom)
und hält den Verlauf selbst, weil das Backend zustandslos ist.

Am Ende eines Auftrags, der in diesem Chat gestartet wurde, fragt der Chat, ob der Bericht per E-Mail gesendet
werden soll. Die Frage stellt Code, nicht das Modell; gesendet wird nur nach einem Ja.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator

import requests

HELP = "Befehle: /help zeigt Beispiele, /neu beginnt ein neues Gespräch, /ende beendet den Chat."
EXAMPLES = """\
Beispiele, was du schreiben kannst:

  Videos finden
    Finde Videos zum Thema RAG oder Fine-Tuning (nennt erst die Kosten)

  Was läuft gerade?
    Was läuft gerade auf meinen Kanälen?
    Zeig mir den Nachtbericht
    Starte eine neue Beobachtung (nennt erst die Kosten)

  Video auswerten
    Werte https://www.youtube.com/watch?v=... aus
    Wie weit ist der Auftrag?

  Ergebnisse ansehen
    Welche Videos sind schon da?
    Fasse das Video zusammen
    Welche Fragen lässt das Video offen?
    Welche Themenwünsche gibt es?
    Zeig mir die 10 Fragen mit den meisten Likes
    Wie viele Kommentare sind Fragen, Beiträge und Themenwünsche?
    Zeig mir den Bericht

  Bericht versenden
    Schick mir den Bericht per E-Mail

  Sonstiges
    Wie viel vom YouTube-Tageslimit ist verbraucht?

Ein Video nennst du mit Adresse, ID oder einem Teil des Titels.
Befehle: /help diese Beispiele, /neu neues Gespräch, /ende beenden.
"""
YES, NO = ("j", "ja", "y", "yes"), ("", "n", "nein", "no")


def ask(url: str, messages: list[dict], session: requests.Session | None = None) -> Iterator[str]:
    """Schickt den Verlauf und liefert die Antwort stückweise."""
    r = (session or requests).post(f"{url.rstrip('/')}/v1/chat/completions",
                                   json={"model": "ytagent", "messages": messages, "stream": True}, stream=True,
                                   timeout=(5, 600))
    if r.status_code == 401:
        raise RuntimeError("Das Backend verlangt einen Schlüssel: YTAGENT_API_KEY in der .env setzen, mit demselben "
                           "Wert wie beim Backend.")
    if r.status_code != 200:
        raise RuntimeError(f"Backend antwortet mit {r.status_code}: {r.text[:300]}")
    for raw in r.iter_lines():
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            return
        body = json.loads(data)
        if "error" in body:
            raise RuntimeError(body["error"]["message"])
        piece = body["choices"][0]["delta"].get("content")
        if piece:
            yield piece


class MailQuestion:
    """Merkt sich, nach welchen Aufträgen schon gefragt wurde, und stellt die Frage je fertigem Auftrag einmal."""

    def __init__(self, url: str, session: requests.Session | None = None):
        self.url, self.http = url.rstrip("/"), session or requests
        self.lock = threading.Lock()
        self.pending: dict | None = None  # der Auftrag, zu dem gerade eine Antwort erwartet wird
        self.to = ""
        self.asked: set[int] = set()
        self.mailed: set[str] = set()  # Videos, deren Bericht in diesem Chat schon rausging
        state = self._get("/mail") or {}
        if state.get("bereit"):
            self.to = state.get("an", "")
        # Aufträge von vor dem Start dieses Chats: nicht mehr fragen
        self.asked = {j["id"] for j in self._get("/jobs") or [] if j["status"] not in ("wartet", "läuft")}

    def _get(self, path: str):
        try:
            r = self.http.get(self.url + path, timeout=5)
            return r.json() if r.status_code == 200 else None
        except (requests.RequestException, ValueError, AttributeError):
            return None

    def running(self) -> bool:
        return any(j["status"] in ("wartet", "läuft") for j in self._get("/jobs") or [])

    def check(self) -> str | None:
        """Die Frage zum nächsten fertigen Auftrag aus dem Chat, sonst None."""
        with self.lock:
            if self.pending:
                return None
            for j in self._get("/jobs") or []:
                if j["id"] in self.asked or j["status"] in ("wartet", "läuft"):
                    continue
                self.asked.add(j["id"])
                title = (j.get("result") or {}).get("video") or j["video_id"]
                if j["status"] != "fertig":
                    return f"\nAuftrag {j['id']} endet mit „{j['status']}“: {j.get('message', '')}\n"
                if not j.get("attended") or j.get("mail") or not self.to or j["video_id"] in self.mailed:
                    note = f" Mail: {j['mail']}." if j.get("mail") else ""
                    return f"\nAuftrag {j['id']} ist fertig: „{title}“.{note}\n"
                self.pending = j
                return (f"\nAuftrag {j['id']} ist fertig: „{title}“.\n"
                        f"Bericht per E-Mail an {self.to} senden? [j/N] ")
            return None

    def answer(self, text: str) -> tuple[str, bool]:
        """Wertet die Antwort auf die offene Frage aus. Liefert (Meldung, erledigt); nicht erledigt heißt: Der Text
        war keine Antwort, sondern eine neue Nachricht an den Agenten, und es wird nicht gesendet."""
        with self.lock:
            job, self.pending = self.pending, None
        if text.lower() not in YES:
            return "Nicht gesendet.\n", text.lower() in NO
        try:
            r = self.http.post(f"{self.url}/videos/{job['video_id']}/mail", timeout=90)
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            return f"Nicht gesendet: {e}\n", True
        if r.status_code != 200:
            return f"Nicht gesendet: {body.get('detail', r.status_code)}\n", True
        self.mailed.add(job["video_id"])
        return f"Gesendet an {body['an']}.\n", True


def loop(url: str, read: Callable[[str], str] = input, write: Callable[[str], None] | None = None,
         session: requests.Session | None = None, watch: float = 0.0, key: str = "") -> None:
    """key: Schlüssel des Backends (YTAGENT_API_KEY), geht als Bearer-Token mit jeder Anfrage. watch: Sekunden zwischen zwei Blicken auf die Aufträge, während auf eine Eingabe gewartet wird; 0 schaut
    nur vor jeder Eingabe nach."""
    write = write or (lambda s: print(s, end="", flush=True))
    messages: list[dict] = []
    if key and session is None:
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {key}"
    mailq = MailQuestion(url, session)
    stop = threading.Event()

    def watcher() -> None:
        while not stop.wait(watch):
            if question := mailq.check():
                write(question)

    if watch > 0:
        threading.Thread(target=watcher, daemon=True, name="ytagent-chat-auftraege").start()
    write(f"YouTube-Research-Agent an {url}. {HELP}\n")
    try:
        while True:
            question = mailq.check()
            try:
                text = read(question or ("" if mailq.pending else "\nDu: ")).strip()
            except (EOFError, KeyboardInterrupt):
                write("\n")
                return
            if mailq.pending:
                note, done = mailq.answer(text)
                write(note)
                if done:
                    continue
            if not text:
                continue
            if text == "/ende":
                return
            if text in ("/help", "/hilfe", "/?"):
                write(EXAMPLES)
                continue
            if text == "/neu":
                messages.clear()
                write("Neues Gespräch.\n")
                continue
            messages.append({"role": "user", "content": text})
            write("Agent: ")
            answer = ""
            try:
                for piece in ask(url, messages, session):
                    answer += piece
                    write(piece)
            except (requests.RequestException, RuntimeError) as e:
                write(f"\nFehler: {e}\n")
                messages.pop()
                continue
            write("\n")
            messages.append({"role": "assistant", "content": answer})
    finally:
        stop.set()
