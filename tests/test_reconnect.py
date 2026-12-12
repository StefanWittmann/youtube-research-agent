"""Tests der DSL-Neuverbindung. Nur Attrappen: keine echte FRITZ!Box, gefälschte Uhr, gefälschtes sleep."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ytagent.config import Settings
from ytagent.net import reconnect as mod
from ytagent.net.reconnect import reconnect, reconnect_status
from ytagent.schemas import ReconnectResult
from ytagent.store import Store


class Clock:
    def __init__(self):
        self.t = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.t

    def add(self, **kw) -> None:
        self.t += timedelta(**kw)


class FakeBox:
    """Liefert die IPs der Reihe nach (die letzte wiederholt sich); eine Ausnahme in der Liste wird geworfen."""

    def __init__(self, *ips, fail_reconnect: bool = False):
        self.ips, self.fail_reconnect, self.reconnects = list(ips), fail_reconnect, 0

    def external_ip(self):
        ip = self.ips.pop(0) if len(self.ips) > 1 else self.ips[0]
        if isinstance(ip, Exception):
            raise ip
        return ip

    def force_reconnect(self) -> None:
        self.reconnects += 1
        if self.fail_reconnect:
            raise RuntimeError("UPnPError 707")


@pytest.fixture(autouse=True)
def no_real_box(monkeypatch):
    """Sicherung: Kein Test darf die echte Box-Klasse anlegen."""

    def forbidden(*a, **kw):
        raise AssertionError("Test wollte eine echte FritzBox anlegen")

    monkeypatch.setattr(mod, "FritzBox", forbidden)


@pytest.fixture
def env(tmp_path):
    class Env:
        store = Store(tmp_path)
        clock = Clock()
        slept: list[float] = []

        def run(self, box=None, mode="auto", confirm=None, **settings):
            s = Settings(reconnect_mode=mode, **settings)
            return reconnect(self.store, s, confirm=confirm, fritz=box, sleep=self.slept.append, now=self.clock)

        def log(self) -> list[ReconnectResult]:
            p = self.store.root / "reconnects.jsonl"
            if not p.exists():
                return []
            return [ReconnectResult.model_validate_json(ln) for ln in p.read_text(encoding="utf-8").splitlines()]

    e = Env()
    e.slept = []
    return e


def new_ip_box(**kw) -> FakeBox:
    return FakeBox("1.1.1.1", RuntimeError("getrennt"), None, "2.2.2.2", **kw)


def test_off(env):
    box = new_ip_box()
    r = env.run(box, mode="off")
    assert r.skipped and not r.changed and box.reconnects == 0
    assert env.log() == [r]


def test_unbekannter_modus_gilt_als_off(env):
    box = new_ip_box()
    assert env.run(box, mode="immer").skipped and box.reconnects == 0


def test_ask_ohne_confirm(env):
    box = new_ip_box()
    r = env.run(box, mode="ask")
    assert r.skipped and not r.changed and box.reconnects == 0
    assert env.log() == [r]


def test_ask_mit_nein(env):
    box, asked = new_ip_box(), []
    r = env.run(box, mode="ask", confirm=lambda text: asked.append(text) or False)
    assert r.skipped and not r.changed and box.reconnects == 0
    assert "Haushalt" in asked[0] and "halbe Minute" in asked[0] and "Telefonate" in asked[0]
    assert env.log() == [r]


def test_ask_mit_ja_loest_genau_eine_aus(env):
    box = new_ip_box()
    r = env.run(box, mode="ask", confirm=lambda text: True)
    assert box.reconnects == 1
    assert (r.old_ip, r.new_ip, r.changed, r.skipped) == ("1.1.1.1", "2.2.2.2", True, "")
    assert env.log() == [r]


def test_neue_ip(env):
    box = new_ip_box()
    r = env.run(box)
    assert r.changed and r.new_ip == "2.2.2.2" and r.at == env.clock.t
    assert sum(env.slept) <= 90  # Fehler während der Trennung brechen das Warten nicht ab


def test_gleiche_ip_kein_zweites_trennen(env):
    box = FakeBox("1.1.1.1", None, "1.1.1.1")
    r = env.run(box)
    assert (r.old_ip, r.new_ip, r.changed, r.skipped) == ("1.1.1.1", "1.1.1.1", False, "")
    assert box.reconnects == 1
    assert env.run(box).skipped and box.reconnects == 1  # sofort danach: Mindestabstand


def test_alte_ip_vor_der_trennung_ist_noch_kein_ergebnis(env):
    box = FakeBox("1.1.1.1", "1.1.1.1", "1.1.1.1", None, "2.2.2.2")
    assert env.run(box).new_ip == "2.2.2.2"


def test_leitung_kommt_nicht_zurueck(env):
    box = FakeBox("1.1.1.1", None)
    r = env.run(box, reconnect_wait_seconds=10)
    assert (r.new_ip, r.changed, r.skipped) == (None, False, "")
    assert sum(env.slept) == 10


def test_tagesgrenze(env):
    for _ in range(3):
        assert not env.run(new_ip_box()).skipped
        env.clock.add(minutes=31)
    box = new_ip_box()
    r = env.run(box)
    assert "Tagesgrenze" in r.skipped and box.reconnects == 0
    env.clock.add(days=1)  # am nächsten Tag geht es wieder
    assert not env.run(new_ip_box()).skipped


def test_mindestabstand(env):
    assert not env.run(new_ip_box()).skipped
    env.clock.add(minutes=29)
    box = new_ip_box()
    r = env.run(box)
    assert "Mindestabstand" in r.skipped and box.reconnects == 0
    env.clock.add(minutes=1)
    assert not env.run(new_ip_box()).skipped


def test_box_nicht_erreichbar(env):
    box = FakeBox(OSError("keine Route"))
    r = env.run(box)
    assert "nicht erreichbar" in r.skipped and box.reconnects == 0 and not r.changed
    assert env.log() == [r]


def test_aufbau_der_box_scheitert(env, monkeypatch):
    def boom(host, user, password):
        raise OSError(f"Anmeldung {user}:{password} gescheitert")

    monkeypatch.setattr(mod, "FritzBox", boom)
    r = env.run(None, fritz_host="attrappe.invalid", fritz_user="benutzer", fritz_password="geheim")
    assert "nicht erreichbar" in r.skipped
    assert "geheim" not in r.skipped and "benutzer" not in r.skipped


def test_zugangsdaten_fehlen(env):
    r = env.run(None, fritz_host="attrappe.invalid", fritz_user="", fritz_password="")
    assert "Zugangsdaten" in r.skipped  # die Sicherung no_real_box zeigt: keine Box angelegt
    assert env.log() == [r]


def test_ausnahme_bei_force_reconnect_gilt_als_ausgeloest(env):
    box = new_ip_box(fail_reconnect=True)
    r = env.run(box)
    assert (r.changed, r.skipped, box.reconnects) == (True, "", 1)
    assert "Mindestabstand" in env.run(new_ip_box()).skipped  # zählt im Protokoll als ausgelöst


def test_protokoll_enthaelt_jeden_fall(env):
    results = [
        env.run(new_ip_box(), mode="off"),
        env.run(new_ip_box(), mode="ask"),
        env.run(FakeBox(OSError("weg"))),
        env.run(new_ip_box()),
        env.run(new_ip_box()),  # Mindestabstand
    ]
    assert env.log() == results
    assert [bool(r.skipped) for r in results] == [True, True, True, False, True]


def test_uebersprungene_zaehlen_nicht(env):
    for _ in range(5):
        assert env.run(new_ip_box(), mode="ask").skipped
    box = new_ip_box()
    r = env.run(box)
    assert not r.skipped and box.reconnects == 1


def test_status(env):
    s = Settings(reconnect_mode="auto")
    st = reconnect_status(env.store, s, now=env.clock)
    assert (st["today"], st["last"], st["allowed"], st["reason"]) == (0, None, True, "")
    env.run(new_ip_box())
    env.run(new_ip_box())  # übersprungen
    st = reconnect_status(env.store, s, now=env.clock)
    assert st["today"] == 1 and st["last"]["new_ip"] == "2.2.2.2"
    assert not st["allowed"] and "Mindestabstand" in st["reason"]
    assert not reconnect_status(env.store, Settings(reconnect_mode="off"), now=env.clock)["allowed"]
