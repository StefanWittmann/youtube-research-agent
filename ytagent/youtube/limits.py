"""LimitGuard: Budget-Buch für die Data API, Drosselung und Umgang mit IP-Sperren."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypeVar
from zoneinfo import ZoneInfo

from ..config import Settings
from ..store import Store

T = TypeVar("T")

PACIFIC = ZoneInfo("America/Los_Angeles")  # Google setzt das Kontingent um Mitternacht Pazifik-Zeit zurück
BUDGET_FILE = "budget.json"


class QuotaExceeded(Exception):
    """Die API meldet 403 quotaExceeded: Tageskontingent verbraucht."""


class QuotaStop(Exception):
    """Eigene Schwelle erreicht (quota_stop_share von quota_per_day)."""


class IpBlocked(Exception):
    """Die IP-Sperre besteht nach Pausen und Neuverbindung weiter."""


class CommentsDisabled(Exception):
    """Kommentare sind am Video abgeschaltet."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LimitGuard:
    def __init__(
        self,
        store: Store,
        settings: Settings | None = None,
        on_ip_block: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = _utc_now,
    ):
        self.store = store
        self.settings = settings or Settings()
        self.on_ip_block = on_ip_block
        self.sleep = sleep
        self.now = now
        self._last: dict[str, datetime] = {}  # letzter Abruf je Art
        self._lock = threading.Lock()  # nie parallel

    # -- Budget-Buch -----------------------------------------------------------------------------------------------
    def _today(self) -> str:
        return self.now().astimezone(PACIFIC).date().isoformat()

    def _book(self) -> dict:
        return self.store.read_json(BUDGET_FILE, {"days": {}, "last_block": None})

    @property
    def stop_at(self) -> int:
        return int(self.settings.quota_per_day * self.settings.quota_stop_share)

    def spend(self, units: int, allow_over: bool = False) -> None:
        """Bucht Einheiten für heute. Vor dem Abruf aufrufen; über der Schwelle QuotaStop, außer allow_over."""
        with self._lock:
            book, today = self._book(), self._today()
            used = book["days"].get(today, 0)
            if not allow_over and used + units > self.stop_at:
                raise QuotaStop(f"Schwelle erreicht: {used} von {self.stop_at} Einheiten verbraucht, {units} angefragt.")
            book["days"][today] = used + units
            self.store.write_json(BUDGET_FILE, book)

    # -- Drosselung ------------------------------------------------------------------------------------------------
    def throttle(self, kind: str) -> None:
        """Wartet, bis der Mindestabstand seit dem letzten Abruf derselben Art (api, transcript) vorbei ist."""
        gaps = {"api": self.settings.api_gap, "transcript": self.settings.transcript_gap}
        if kind not in gaps:
            raise ValueError(f"Unbekannte Abruf-Art: {kind!r}")
        with self._lock:
            last = self._last.get(kind)
            if last is not None:
                wait = random.uniform(*gaps[kind]) - (self.now() - last).total_seconds()
                if wait > 0:
                    self.sleep(wait)
            self._last[kind] = self.now()

    # -- IP-Sperre -------------------------------------------------------------------------------------------------
    def _note_block(self) -> None:
        book = self._book()
        book["last_block"] = self.now().isoformat()
        self.store.write_json(BUDGET_FILE, book)

    def run_ip_guarded(self, call: Callable[[], T], is_block: Callable[[Exception], bool]) -> T:
        """Führt call aus. Bei Sperre: Pausen laut backoff_minutes, dann einmal on_ip_block, sonst IpBlocked."""
        try:
            return call()
        except Exception as e:
            if not is_block(e):
                raise
        self._note_block()
        for minutes in self.settings.backoff_minutes:
            self.sleep(minutes * 60)
            try:
                return call()
            except Exception as e:
                if not is_block(e):
                    raise
        if self.on_ip_block is not None and self.on_ip_block():
            try:
                return call()
            except Exception as e:
                if not is_block(e):
                    raise
        raise IpBlocked("IP-Sperre besteht nach Pausen und Neuverbindung weiter.")

    # -- Auskunft --------------------------------------------------------------------------------------------------
    def status(self) -> dict:
        book, today = self._book(), self._today()
        return {
            "day": today,  # Tag nach Pazifik-Zeit
            "used": book["days"].get(today, 0),
            "limit": self.settings.quota_per_day,
            "stop_at": self.stop_at,
            "last_block": book.get("last_block"),
        }
