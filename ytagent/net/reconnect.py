"""DSL-Neuverbindung über die FRITZ!Box (TR-064, ForceTermination), um eine neue öffentliche IPv4 zu bekommen.

Die Trennung nimmt dem ganzen Haushalt für etwa eine halbe Minute das Internet. Deshalb gelten Schutzregeln
(Schalter, Tagesgrenze, Mindestabstand, Rückfrage), und jeder Aufruf steht in data/reconnects.jsonl.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from ..config import Settings
from ..schemas import ReconnectResult
from ..store import Store

LOG = "reconnects.jsonl"
POLL_SECONDS = 3  # Abstand zwischen zwei IP-Abfragen beim Warten
BOX_TIMEOUT = 10  # Sekunden je Anfrage an die Box

CONFIRM_TEXT = (
    "DSL-Neuverbindung über die FRITZ!Box auslösen? Das Internet ist dann im ganzen Haushalt etwa eine halbe "
    "Minute weg, und laufende Telefonate über die FRITZ!Box brechen ab."
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class FritzBox:
    """Kapselt fritzconnection. Der Aufbau spricht schon mit der Box, deshalb erst beim echten Aufruf anlegen."""

    def __init__(self, host: str, user: str, password: str):
        from fritzconnection import FritzConnection  # erst hier, damit Tests ohne Box laufen
        from fritzconnection.lib.fritzstatus import FritzStatus

        self._fc = FritzConnection(address=host, user=user or None, password=password, timeout=BOX_TIMEOUT)
        self._status = FritzStatus(fc=self._fc)

    def external_ip(self) -> str | None:
        """Öffentliche IPv4 oder None, solange die Leitung keine hat."""
        return self._status.external_ip or None

    def force_reconnect(self) -> None:
        """Trennt die Internetverbindung; die Box wählt sich danach selbst neu ein."""
        self._fc.reconnect()


def _triggered(store: Store) -> list[ReconnectResult]:
    """Alle wirklich ausgelösten Neuverbindungen aus dem Protokoll, älteste zuerst."""
    p = store.root / LOG
    if not p.exists():
        return []
    rows = [ReconnectResult.model_validate_json(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [r for r in rows if not r.skipped]


def _today(done: list[ReconnectResult], now: datetime) -> int:
    """Zahl der Neuverbindungen am heutigen Tag (Tag in der Zeitzone der Uhr, also UTC)."""
    return sum(1 for r in done if r.at.astimezone(now.tzinfo).date() == now.date())


def _blocked(settings: Settings, done: list[ReconnectResult], now: datetime) -> str:
    """Grund, warum Schalter, Tagesgrenze oder Mindestabstand eine Neuverbindung verbieten; sonst leer."""
    if settings.reconnect_mode not in ("ask", "auto"):
        return "Neuverbindung ist abgeschaltet (RECONNECT=off)."
    if _today(done, now) >= settings.reconnect_max_per_day:
        return f"Tagesgrenze erreicht: heute schon {settings.reconnect_max_per_day} Neuverbindungen."
    if done:
        since = now - done[-1].at
        if since < timedelta(minutes=settings.reconnect_min_gap_minutes):
            return (
                f"Mindestabstand nicht erreicht: letzte Neuverbindung vor {int(since.total_seconds() // 60)} Minuten, "
                f"nötig sind {settings.reconnect_min_gap_minutes}."
            )
    return ""


def _ip(fritz: Any) -> str | None:
    """IP abfragen; während der Trennung sind Fehler und leere Antworten normal."""
    try:
        ip = fritz.external_ip()
    except Exception:
        return None
    return ip if ip and ip != "0.0.0.0" else None


def _wait_for_ip(fritz: Any, old_ip: str | None, wait_seconds: float, sleep: Callable[[float], Any]) -> str | None:
    """Wartet, bis die Leitung wieder steht, und liefert die IP danach (None, wenn sie in der Zeit nicht kommt)."""
    waited, was_down, ip = 0.0, False, None
    while waited < wait_seconds:
        step = min(POLL_SECONDS, wait_seconds - waited)
        sleep(step)
        waited += step
        ip = _ip(fritz)
        if ip is None:
            was_down = True
        elif was_down or ip != old_ip:
            return ip
        # sonst: noch die alte IP und keine Trennung gesehen; die Box hat vermutlich noch nicht getrennt
    return ip


def reconnect(
    store: Store,
    settings: Settings | None = None,
    confirm: Callable[[str], bool] | None = None,
    fritz: Any = None,
    sleep: Callable[[float], Any] = time.sleep,
    now: Callable[[], datetime] = _utcnow,
) -> ReconnectResult:
    """Löst eine DSL-Neuverbindung aus, wenn die Schutzregeln es erlauben, und protokolliert das Ergebnis.

    `fritz` ist für Tests: ein Objekt mit external_ip() und force_reconnect(). Ohne es wird die echte Box benutzt.
    """
    settings = settings or Settings()
    at = now()

    def done(old_ip: str | None = None, new_ip: str | None = None, skipped: str = "") -> ReconnectResult:
        changed = bool(new_ip) and new_ip != old_ip
        result = ReconnectResult(at=at, old_ip=old_ip, new_ip=new_ip, changed=changed, skipped=skipped)
        store.append_jsonl(LOG, result)
        return result

    reason = _blocked(settings, _triggered(store), at)
    if reason:
        return done(skipped=reason)

    # Nur im Heimnetz: ohne Box (unterwegs, VPN) oder ohne Zugangsdaten gibt es keine Neuverbindung.
    unreachable = "FRITZ!Box nicht erreichbar (unterwegs oder VPN?)."
    if fritz is None:
        if not settings.fritz_password:
            return done(skipped="Zugangsdaten für die FRITZ!Box fehlen (FRITZ_USER, FRITZ_PASSWORD).")
        try:
            fritz = FritzBox(settings.fritz_host, settings.fritz_user, settings.fritz_password)
        except Exception:  # Text der Ausnahme bewusst nicht übernehmen
            return done(skipped=unreachable)
    try:
        old_ip = fritz.external_ip() or None
    except Exception:
        return done(skipped=unreachable)

    if settings.reconnect_mode == "ask":
        if confirm is None:
            return done(old_ip, old_ip, skipped="Rückfrage nötig (RECONNECT=ask), aber niemand kann gefragt werden.")
        if not confirm(CONFIRM_TEXT):
            return done(old_ip, old_ip, skipped="Neuverbindung abgelehnt.")

    try:
        fritz.force_reconnect()
    except Exception:
        pass  # ForceTermination wirft je nach Box einen Fehler, obwohl die Trennung läuft

    return done(old_ip, _wait_for_ip(fritz, old_ip, settings.reconnect_wait_seconds, sleep))


def reconnect_status(store: Store, settings: Settings | None = None, now: Callable[[], datetime] = _utcnow) -> dict:
    """Stand laut Protokoll, ohne Zugriff auf die Box: Zahl heute, letzte Neuverbindung, ob eine erlaubt wäre."""
    settings = settings or Settings()
    at = now()
    done = _triggered(store)
    reason = _blocked(settings, done, at)
    return {
        "mode": settings.reconnect_mode,
        "today": _today(done, at),
        "max_per_day": settings.reconnect_max_per_day,
        "last": done[-1].model_dump(mode="json") if done else None,
        "allowed": not reason,
        "reason": reason,
    }
