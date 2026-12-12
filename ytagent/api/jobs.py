"""Aufträge im Hintergrund: Die Kette läuft für ein Video in einem eigenen Thread, immer nur ein Auftrag zugleich
(sonst greift die Drosselung des LimitGuard nicht). Der Stand liegt nur im Speicher; die Ergebnisse liegen in der
Ablage, ein nach einem Neustart neu angemeldeter Auftrag setzt dort fort.

Mail am Ende: Ein Auftrag ohne Mensch (attended=False, etwa über POST /videos) sendet den Bericht von selbst, wenn
der Versand eingerichtet und MAIL_AUTO an ist. Bei einem Auftrag aus dem Chat fragt der Chat den Menschen.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel

from .. import mail
from ..config import Settings
from ..pipeline import run_pipeline
from ..store import Store
from ..youtube.limits import IpBlocked, LimitGuard, QuotaExceeded, QuotaStop

Progress = Callable[[str, str], None]


class Job(BaseModel):
    id: int
    video_id: str
    status: str = "wartet"  # wartet | läuft | fertig | angehalten | fehler
    stage: str = ""  # Stufe der Kette, solange der Auftrag läuft
    message: str = ""
    result: dict = {}
    created_at: datetime
    finished_at: datetime | None = None
    attended: bool = False  # ein Mensch hat den Auftrag im Chat gestartet und wird am Ende nach der Mail gefragt
    mail: str = ""  # leer, "gesendet an ..." oder "nicht gesendet: ..."


def default_runner(store: Store, settings: Settings) -> Callable[[str, Progress], dict]:
    """Die echte Kette. Ein LimitGuard je Auftrag; ohne Neuverbindung: Bei einer IP-Sperre hält der Auftrag an."""

    def run(vid: str, progress: Progress) -> dict:
        return run_pipeline(vid, store, LimitGuard(store, settings), progress)

    return run


class JobManager:
    def __init__(self, store: Store, settings: Settings | None = None,
                 runner: Callable[[str, Progress], dict] | None = None,
                 mailer: Callable[[str], str] | None = None):
        settings = settings or Settings()
        self.runner = runner or default_runner(store, settings)
        # mailer(video_id) sendet den Bericht und nennt den Empfänger; None: kein Versand von selbst
        self.mailer = mailer
        if mailer is None and settings.mail_auto and mail.ready(settings):
            self.mailer = lambda vid: mail.send_report(store, vid, settings)
        self.jobs: dict[int, Job] = {}
        self._queue: queue.Queue[int] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, vid: str, attended: bool = False) -> Job:
        """Meldet ein Video an. Läuft oder wartet schon ein Auftrag für das Video, kommt dieser zurück.
        attended: Ein Mensch wartet im Chat auf das Ergebnis; dann sendet der Auftrag keine Mail von selbst."""
        with self._lock:
            for job in self.jobs.values():
                if job.video_id == vid and job.status in ("wartet", "läuft"):
                    return job
            job = Job(id=len(self.jobs) + 1, video_id=vid, attended=attended, created_at=datetime.now(UTC))
            self.jobs[job.id] = job
            self._queue.put(job.id)
            if not self._thread or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, daemon=True, name="ytagent-auftraege")
                self._thread.start()
            return job

    def get(self, job_id: int) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[Job]:
        return list(self.jobs.values())

    def wait(self, timeout: float = 10.0) -> None:
        """Wartet, bis alle angemeldeten Aufträge abgearbeitet sind (für Tests)."""
        end = datetime.now(UTC).timestamp() + timeout
        while self._queue.unfinished_tasks and datetime.now(UTC).timestamp() < end:
            threading.Event().wait(0.01)

    def _work(self) -> None:
        while True:
            try:
                job = self.jobs[self._queue.get(timeout=1.0)]
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            job.status = "läuft"

            def progress(stage: str, text: str, job: Job = job) -> None:
                job.stage, job.message = stage, text

            try:
                job.result = self.runner(job.video_id, progress)
                status, message = "fertig", ""
            except QuotaStop as e:
                status, message = "angehalten", f"Eigene Budget-Schwelle der YouTube-API erreicht: {e}"
            except QuotaExceeded as e:
                status, message = "angehalten", f"Tageskontingent der YouTube-API erschöpft: {e}"
            except IpBlocked as e:
                status, message = "angehalten", f"IP-Sperre bei YouTube: {e}"
            except Exception as e:  # noqa: BLE001 - der Auftrag meldet den Fehler, der Thread läuft weiter
                status, message = "fehler", f"{type(e).__name__}: {e}"[:500]
            if status == "fertig" and not job.attended and self.mailer:
                job.stage, job.message = "mail", "Bericht per E-Mail senden"
                try:
                    job.mail = f"gesendet an {self.mailer(job.video_id)}"
                except Exception as e:  # noqa: BLE001 - der Auftrag bleibt fertig, die Mail meldet ihren Fehler
                    job.mail = f"nicht gesendet: {e}"[:300]
            # der Stand wechselt erst nach der Mail: Wer "fertig" liest, sieht auch schon, was aus der Mail wurde
            job.status, job.message = status, message
            job.finished_at = datetime.now(UTC)
            self._queue.task_done()
