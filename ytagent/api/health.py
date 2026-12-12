"""Zustand des Backends für /health. Alles per Code und ohne Kosten: kein Modell-Lauf, kein Aufruf bei YouTube,
keine Mail. Der Modell-Server wird nur nach seiner Modell-Liste gefragt (GET /v1/models, kurze Wartezeit).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import requests

from .. import config, mail
from ..store import Store
from ..youtube.limits import LimitGuard
from .jobs import JobManager

STARTED = time.time()
Probe = Callable[[str, str], list[str]]


def model_ids(url: str, key: str, timeout: float = 2.0) -> list[str]:
    """Die Modelle, die der Modell-Server meldet. Wirft bei jedem Fehler."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.get(f"{url.rstrip('/')}/v1/models", headers=headers, timeout=timeout)
    r.raise_for_status()
    return [m.get("id", "") for m in r.json().get("data", [])]


def _model(settings: config.Settings, probe: Probe) -> tuple[dict, str | None]:
    ep = config.ENDPOINTS.get(settings.endpoint)
    if ep is None:
        return {"endpunkt": settings.endpoint, "erreichbar": False}, f"Modell-Endpunkt „{settings.endpoint}“ ist unbekannt."
    out: dict = {"endpunkt": settings.endpoint, "modell": ep["model"]}
    if ep.get("vendor") == "anthropic":  # Azure: keine Liste abfragen, nur die Angaben prüfen
        out["erreichbar"] = None
        return out, None if ep["url"] else "Für den Azure-Endpunkt fehlt AZURE_ANTHROPIC_URL."
    out["adresse"] = ep["url"]
    try:
        ids = probe(ep["url"], ep["key"])
    except Exception as e:  # noqa: BLE001 - jeder Fehler heißt: nicht erreichbar
        out["erreichbar"] = False
        return out, f"Modell-Server {ep['url']} antwortet nicht ({type(e).__name__}); Chat und Auswertung laufen nicht."
    out["erreichbar"], out["modell_gemeldet"] = True, ep["model"] in ids
    if not out["modell_gemeldet"]:
        return out, f"Der Modell-Server meldet das Modell „{ep['model']}“ nicht (gemeldet: {', '.join(ids) or 'keines'})."
    return out, None


def check(store: Store, settings: config.Settings, jobs: JobManager, probe: Probe = model_ids) -> dict:
    """Alle Prüfungen. status: ok | eingeschränkt | gestört. gestört heißt: Die Ablage ist nicht benutzbar."""
    problems: list[str] = []

    root = store.root
    usable = root.is_dir() and os.access(root, os.R_OK | os.W_OK | os.X_OK)
    ablage = {"ordner": str(root), "benutzbar": usable, "videos": len(store.video_ids()) if usable else 0}
    if not usable:
        problems.append(f"Ablage {root} fehlt oder ist nicht beschreibbar.")

    modell, problem = _model(settings, probe)
    if problem:
        problems.append(problem)

    youtube: dict = {"schluessel": bool(settings.youtube_api_key)}
    if not settings.youtube_api_key:
        problems.append("YOUTUBE_API_KEY fehlt; neue Videos lassen sich nicht abholen.")
    if usable:
        limit = LimitGuard(store, settings).status()
        youtube |= {"verbraucht": limit["used"], "tagesgrenze": limit["limit"], "halt_bei": limit["stop_at"],
                    "letzte_sperre": limit["last_block"]}
        if limit["used"] >= limit["stop_at"]:
            problems.append(f"Tagesbudget der YouTube-API erreicht ({limit['used']} von {limit['stop_at']}).")

    all_jobs = jobs.list()
    auftraege = {s: sum(j.status == s for j in all_jobs) for s in ("läuft", "wartet", "fertig", "angehalten", "fehler")}

    status = "gestört" if not usable else "eingeschränkt" if problems else "ok"
    return {
        "status": status,
        "probleme": problems,
        "ablage": ablage,
        "modell": modell,
        "youtube": youtube,
        "mail": {"bereit": mail.ready(settings), "auto": settings.mail_auto, "fehlt": mail.missing(settings)},
        "auftraege": auftraege,
        "schutz": {"token": bool(settings.api_key)},
        "laeuft_seit_sekunden": int(time.time() - STARTED),
    }
