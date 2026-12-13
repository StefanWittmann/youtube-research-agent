"""Eigene Videos: Liste in der Ablage, Laden ohne Modell, Vormerken und Auswerten. Ohne Netz und ohne Modell."""

from __future__ import annotations

import argparse

import pytest
from test_nachladen import VID, first_fetch, guard, store  # noqa: F401  (Fixtures und erstes Abholen)

from ytagent import cli, eigene
from ytagent.config import Settings
from ytagent.youtube.comments import Refresh

NEU = "zyxwvutsrqp"


def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"ja": False, "offen": False, "auswerten": False, "mail": False, "no_mail": False, **kw})


def settings(store) -> Settings:
    return Settings(data_dir=store.root, youtube_api_key="k")


def still(monkeypatch, *names):
    """Ersetzt Schritte der Kette durch Zähler; Rückgabe: Liste der Aufrufe (Name, Video)."""
    calls = []
    for name in names:
        monkeypatch.setattr(cli, name, lambda vid, *a, _n=name, **k: calls.append((_n, vid)))
    return calls


def test_liste_eintragen_entfernen(store):
    assert eigene.add(store, VID) and not eigene.add(store, VID)
    assert [v["id"] for v in eigene.load(store)] == [VID]
    assert eigene.pending(store) == []  # ob eine Auswertung aussteht, entscheidet erst das Laden
    assert eigene.remove(store, VID) and not eigene.remove(store, VID)
    assert eigene.load(store) == []


def test_cli_eigen_nimmt_adressen(store, capsys):
    cli.cmd_eigen(store, argparse.Namespace(urls=[f"https://www.youtube.com/watch?v={NEU}", NEU], entfernen=False))
    out = capsys.readouterr().out
    assert "Eingetragen" in out and "Schon in der Liste" in out and "in der Liste: 1" in out
    cli.cmd_eigen(store, argparse.Namespace(urls=[NEU], entfernen=True))
    assert eigene.load(store) == []


def test_leere_liste(store):
    with pytest.raises(SystemExit, match="leer"):
        cli.cmd_eigene(store, settings(store), args(ja=True), tty=False)


def test_laedt_nur_mit_ja(store, monkeypatch):
    eigene.add(store, NEU)
    calls = still(monkeypatch, "cmd_fetch", "cmd_filter", "cmd_report")
    with pytest.raises(SystemExit, match="--ja"):
        cli.cmd_eigene(store, settings(store), args(), ask=lambda p: pytest.fail("fragt ohne Terminal"), tty=False)
    with pytest.raises(SystemExit, match="Nicht geladen"):
        cli.cmd_eigene(store, settings(store), args(), ask=lambda p: "n", tty=True)
    assert not calls


def test_neues_video_wird_abgeholt_altes_nachgeladen(store, guard, monkeypatch, capsys):
    first_fetch(store, guard)
    eigene.add(store, VID)
    eigene.add(store, NEU)
    eigene.mark(store, VID, auswerten=False)
    monkeypatch.setattr(cli, "cmd_summary", lambda *a, **k: pytest.fail("Modell beim Laden gerufen"))
    monkeypatch.setattr(cli, "cmd_analyze", lambda *a, **k: pytest.fail("Modell beim Laden gerufen"))
    monkeypatch.setattr(cli, "mail_after_run", lambda *a, **k: pytest.fail("Mail beim Laden"))
    calls = still(monkeypatch, "cmd_fetch", "cmd_filter", "cmd_report")
    refreshed = []
    monkeypatch.setattr(cli, "refresh_comments", lambda vid, *a: refreshed.append(vid) or Refresh(
        before=3, after=3, new=0, changed=1, missing=0, units=2, api_count=3))
    store.load_summary = lambda vid: object() if vid == VID else None  # das alte Video ist schon zusammengefasst
    cli.cmd_eigene(store, settings(store), args(ja=True), tty=False)
    assert refreshed == [VID]
    assert calls == [("cmd_filter", VID), ("cmd_report", VID),
                     ("cmd_fetch", NEU), ("cmd_filter", NEU), ("cmd_report", NEU)]
    assert eigene.pending(store) == [NEU]  # nur Likes geändert: keine neue Auswertung für das alte Video
    assert all(v["geladen"] for v in eigene.load(store))
    assert "davon 1 noch abzuholen" in capsys.readouterr().out


def test_neue_kommentare_merken_auswertung_vor(store, guard, monkeypatch):
    first_fetch(store, guard)
    eigene.add(store, VID)
    eigene.mark(store, VID, auswerten=False)
    still(monkeypatch, "cmd_filter", "cmd_report")
    monkeypatch.setattr(cli, "refresh_comments", lambda *a: Refresh(
        before=3, after=5, new=2, changed=0, missing=0, units=2, api_count=5))
    store.load_summary = lambda vid: object()
    cli.cmd_eigene(store, settings(store), args(ja=True), tty=False)
    assert eigene.pending(store) == [VID]


def test_offen_meldet_ueber_rueckgabe(store):
    eigene.add(store, VID)
    with pytest.raises(SystemExit) as e:
        cli.cmd_eigene(store, settings(store), args(offen=True))
    assert e.value.code == 1
    eigene.mark(store, VID, auswerten=True)
    with pytest.raises(SystemExit) as e:
        cli.cmd_eigene(store, settings(store), args(offen=True))
    assert e.value.code == 0


def test_auswerten_ruft_modell_nur_fuer_vorgemerkte(store, monkeypatch, capsys):
    eigene.add(store, VID)
    eigene.add(store, NEU)
    eigene.mark(store, VID, auswerten=True)
    calls = still(monkeypatch, "cmd_summary", "cmd_filter", "cmd_analyze", "cmd_report", "mail_after_run")
    monkeypatch.setattr(cli, "refresh_comments", lambda *a: pytest.fail("lädt beim Auswerten nach"))
    cli.cmd_eigene(store, settings(store), args(auswerten=True), tty=False)
    assert calls == [(n, VID) for n in ("cmd_summary", "cmd_filter", "cmd_analyze", "cmd_report", "mail_after_run")]
    assert eigene.pending(store) == []
    cli.cmd_eigene(store, settings(store), args(auswerten=True), tty=False)
    assert "Keine Auswertung offen" in capsys.readouterr().out
