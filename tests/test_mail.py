"""Tests für den Mail-Versand: Baustein, Auftrag ohne Mensch, Endpunkt, Chat-Werkzeug, Rückfrage im Terminal-Chat
und nach `run`. Kein Mail-Server (Attrappe), alle Daten und Adressen sind erfunden."""

from __future__ import annotations

import argparse
import json
import smtplib

import pytest
from fastapi.testclient import TestClient

from test_backend import VID, Jobs, ask, store, tool_model, tool_result  # noqa: F401 - store ist eine Fixture
from ytagent import chat_client, cli, config, mail
from ytagent.api.app import create_app
from ytagent.api.jobs import JobManager

TO = "empfang@example.invalid"


def settings(store, **kw) -> config.Settings:
    base = dict(data_dir=store.root, mail_to=TO, mail_user="absender@example.invalid", mail_password="geheim-123",
                mail_from_name="Agent")
    return config.Settings(**{**base, **kw})


class Smtp:
    """Attrappe für smtplib.SMTP; merkt sich, was gesendet wurde."""

    sent: list = []
    fail: Exception | None = None

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        if Smtp.fail:
            raise Smtp.fail

    def send_message(self, m):
        Smtp.sent.append(m)


@pytest.fixture(autouse=True)
def fresh_smtp():
    Smtp.sent, Smtp.fail = [], None


def test_mail_traegt_bericht_als_html_und_zahlen_aus_code(store):
    assert mail.send_report(store, VID, settings(store), smtp=Smtp) == TO
    m = Smtp.sent[0]
    body = m.get_body(preferencelist=("plain",)).get_content()
    page = m.get_body(preferencelist=("html",)).get_content()
    assert m["To"] == TO and m["From"] == "Agent <absender@example.invalid>" and "Brot backen" in m["Subject"]
    assert "4 Kommentare | 2 Fragen | 0 Beiträge | 1 Themenwünsche | 1 Dank und Lob" in body and "## Zahlen" in body
    assert not list(m.iter_attachments())  # der Bericht steht in der Mail, nichts hängt an
    assert "<h1" in page and ">Zahlen</h2>" in page and "<table" in page and "Brot backen ohne Hefe" in page
    assert f'<a href="https://www.youtube.com/watch?v={VID}"' in page
    assert "##" not in page and "**" not in page and "](" not in page  # kein Markdown bleibt stehen
    assert "Autorin" not in body + page
    assert json.loads((store.root / "mail.jsonl").read_text())["ok"] is True


def test_html_entschaerft_zeichen_und_setzt_die_formen_des_berichts_um():
    page = mail.to_html("# Titel <b> & Co\n\n> **Achtung:** 3 offen\n\n- „a < b“ ([zum Kommentar](https://x.invalid/?a=1&b=2))\n"
                        "- <https://y.invalid/z>\n\n| Kategorie | gesamt |\n|---|---:|\n| Fragen | 1.200 |\n\nText")
    assert "Titel &lt;b&gt; &amp; Co</h1>" in page and "<strong>Achtung:</strong> 3 offen" in page
    assert "„a &lt; b“" in page and '<a href="https://x.invalid/?a=1&amp;b=2"' in page and ">zum Kommentar</a>" in page
    assert '<a href="https://y.invalid/z"' in page and page.count("<li") == 2 and page.count("<ul") == 1
    assert page.count("<tr>") == 2 and ">Kategorie</th>" in page and ">1.200</td>" in page and "---" not in page
    assert page.rstrip().endswith("Text</p>")


def test_mail_nicht_eingerichtet_und_server_fehler(store):
    with pytest.raises(mail.MailError, match="MAIL_PASSWORD"):
        mail.send_report(store, VID, settings(store, mail_password=""), smtp=Smtp)
    Smtp.fail = smtplib.SMTPAuthenticationError(535, b"Passwort geheim-123 falsch")
    with pytest.raises(mail.MailError) as e:
        mail.send_report(store, VID, settings(store), smtp=Smtp)
    assert "geheim-123" not in str(e.value)  # das Passwort steht in keiner Meldung
    line = json.loads((store.root / "mail.jsonl").read_text())
    assert line["ok"] is False and "geheim-123" not in line["fehler"] and not Smtp.sent


def test_mail_auto_ist_standard_und_abschaltbar(monkeypatch):
    assert config.Settings().mail_auto is True
    for off in ("0", "false", "aus"):
        monkeypatch.setenv("MAIL_AUTO", off)
        assert config.Settings().mail_auto is False


def test_auftrag_ohne_mensch_sendet_von_selbst_aus_dem_chat_nicht(store):
    sent: list[str] = []
    jobs = JobManager(store, settings(store), runner=lambda vid, progress: {"video": "Test"},
                      mailer=lambda vid: sent.append(vid) or TO)
    a = jobs.submit(VID)
    jobs.wait()
    b = jobs.submit(VID, attended=True)
    jobs.wait()
    assert a.mail == f"gesendet an {TO}" and b.mail == "" and sent == [VID]


def test_auftrag_sendet_nicht_ohne_zugang_oder_mit_mail_auto_aus(store, monkeypatch):
    monkeypatch.setattr(mail, "send_report", lambda *a, **k: pytest.fail("darf nicht senden"))
    for s in (settings(store, mail_auto=False), settings(store, mail_to="")):
        jobs = JobManager(store, s, runner=lambda vid, progress: {"video": "Test"})
        job = jobs.submit(VID)
        jobs.wait()
        assert job.status == "fertig" and job.mail == "" and jobs.mailer is None


def test_fehler_beim_senden_laesst_den_auftrag_fertig(store):
    def broken(vid):
        raise mail.MailError("Server weg")

    jobs = JobManager(store, settings(store), runner=lambda vid, progress: {"video": "Test"}, mailer=broken)
    job = jobs.submit(VID)
    jobs.wait()
    assert job.status == "fertig" and job.mail == "nicht gesendet: Server weg"


def app_client(store, model=None, sent=None, s=None, jobs=None):
    sent = [] if sent is None else sent
    return TestClient(create_app(store, s or settings(store), jobs or Jobs(store), model=model,
                                 mailer=lambda vid: sent.append(vid) or TO))


def test_endpunkte_mail(store):
    sent: list[str] = []
    c = app_client(store, sent=sent)
    assert c.get("/mail").json() == {"bereit": True, "an": TO, "auto": True, "fehlt": []}
    assert c.post(f"/videos/{VID}/mail").json() == {"gesendet": True, "an": TO} and sent == [VID]
    assert c.post("/videos/unbekannt99/mail").status_code == 404
    off = TestClient(create_app(store, settings(store, mail_user=""), Jobs(store)))
    assert off.get("/mail").json()["fehlt"] == ["MAIL_USER"]
    assert off.post(f"/videos/{VID}/mail").status_code == 409


def test_werkzeug_bericht_mailen(store):
    sent: list[str] = []
    model = tool_model("bericht_mailen", {"video": "brot backen"})
    ask(app_client(store, model, sent), "Schick mir den Bericht per Mail")
    assert tool_result(model) == {"gesendet": True, "an": TO} and sent == [VID]


def test_auftrag_aus_dem_chat_ist_begleitet(store):
    jobs = Jobs(store)
    model = tool_model("video_auswerten", {"adresse": VID})
    ask(app_client(store, model, jobs=jobs), "Werte das Video aus")
    jobs.wait()
    assert jobs.list()[0].attended is True


class Session:
    """Leitet die Anfragen des Terminal-Chats an den TestClient."""

    def __init__(self, c):
        self.c = c

    def post(self, url, json=None, stream=False, timeout=None):
        r = self.c.post(url.replace("http://backend", ""), json=json)
        r.iter_lines = lambda: iter(r.text.splitlines())
        return r

    def get(self, url, timeout=None):
        return self.c.get(url.replace("http://backend", ""))


def run_chat(store, inputs, sent, jobs=None, s=None):
    jobs = jobs or Jobs(store)
    model = tool_model("video_auswerten", {"adresse": VID}, answer="Auftrag gestartet.")
    c = app_client(store, model, sent, s=s, jobs=jobs)
    lines, prompts, out = iter(inputs), [], []

    def read(prompt):
        jobs.wait()  # der Auftrag ist fertig, bevor die nächste Eingabe kommt
        prompts.append(prompt)
        return next(lines)

    chat_client.loop("http://backend", read=read, write=out.append, session=Session(c))
    return prompts, "".join(out)


def test_chat_hilfe_zeigt_beispiele(store):
    prompts, out = run_chat(store, ["/help", "/hilfe", "/ende"], [])
    assert out.count("Werte https://www.youtube.com/watch?v=... aus") == 2 and "Zeig mir den Bericht" in out
    assert "Agent:" not in out  # /help geht nicht ans Modell


def test_chat_fragt_am_ende_und_sendet_nur_bei_ja(store):
    sent: list[str] = []
    prompts, out = run_chat(store, ["Werte das Video aus", "j", "/ende"], sent)
    assert f"Bericht per E-Mail an {TO} senden? [j/N] " in prompts[1] and "Auftrag 1 ist fertig" in prompts[1]
    assert sent == [VID] and f"Gesendet an {TO}." in out
    assert prompts[2] == "\nDu: "  # nach demselben Auftrag wird nicht noch einmal gefragt


@pytest.mark.parametrize("answer", ["n", "", "nein"])
def test_chat_sendet_nicht_bei_nein(store, answer):
    sent: list[str] = []
    prompts, out = run_chat(store, ["Werte das Video aus", answer, "/ende"], sent)
    assert not sent and "Nicht gesendet." in out and out.count("Agent:") == 1


def test_chat_andere_eingabe_ist_kein_ja_und_geht_als_nachricht_weiter(store):
    sent: list[str] = []
    prompts, out = run_chat(store, ["Werte das Video aus", "Welche Fragen gibt es?", "/ende"], sent)
    assert not sent and "Nicht gesendet." in out and out.count("Agent:") == 2


def test_chat_fragt_nicht_ohne_mail_zugang(store):
    sent: list[str] = []
    prompts, out = run_chat(store, ["Werte das Video aus", "/ende"], sent, s=settings(store, mail_to=""))
    assert "senden?" not in "".join(prompts) and "Auftrag 1 ist fertig" in prompts[1] and not sent


def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"mail": False, "no_mail": False, **kw})


@pytest.mark.parametrize(("kw", "tty", "answer", "auto", "expect"), [
    ({}, True, "j", True, True), ({}, True, "", True, False), ({}, True, "n", True, False),
    ({}, False, None, True, True), ({}, False, None, False, False),
    ({"mail": True}, True, None, False, True), ({"no_mail": True}, False, None, True, False),
])
def test_run_fragt_am_terminal_und_folgt_sonst_mail_auto(store, monkeypatch, capsys, kw, tty, answer, auto, expect):
    sent: list[str] = []
    monkeypatch.setattr(mail, "send_report", lambda st, vid, s: sent.append(vid) or TO)

    def ask_(prompt):
        assert answer is not None, "ohne Terminal und mit --mail wird nicht gefragt"
        return answer

    cli.mail_after_run(VID, store, settings(store, mail_auto=auto), args(**kw), ask=ask_, tty=tty)
    assert (sent == [VID]) is expect


def test_run_ohne_mail_zugang_fragt_nicht(store, monkeypatch):
    monkeypatch.setattr(mail, "send_report", lambda *a: pytest.fail("darf nicht senden"))
    cli.mail_after_run(VID, store, settings(store, mail_password=""), args(), ask=lambda p: pytest.fail("fragt"), tty=True)


def test_schon_ausgewertetes_video_startet_keinen_auftrag(store):
    store.save_report(VID, "# Bericht")
    jobs = Jobs(store)
    model = tool_model("video_auswerten", {"adresse": VID})
    ask(app_client(store, model, jobs=jobs), "Welche Fragen lässt das Video offen?")
    out = tool_result(model)
    assert out["schon_ausgewertet"] is True and out["titel"] == "Brot backen ohne Hefe" and not jobs.list()

    model = tool_model("video_auswerten", {"adresse": VID, "erneut": True})
    ask(app_client(store, model, jobs=jobs), "Werte das Video bitte noch einmal neu aus")
    jobs.wait()
    assert tool_result(model)["auftrag"] == 1 and len(jobs.list()) == 1


def test_chat_fragt_nach_gesendeter_mail_nicht_noch_einmal_zum_selben_video(store):
    sent: list[str] = []
    prompts, out = run_chat(store, ["Werte das Video aus", "j", "Und noch einmal", "/ende"], sent)
    assert sent == [VID] and "".join(prompts).count("senden? [j/N]") == 1
    assert "Auftrag 2 ist fertig" in prompts[3]  # der zweite Auftrag wird nur gemeldet


def test_mail_ohne_kommentare_braucht_die_zusammenfassung(store, tmp_path):
    from datetime import UTC, datetime

    from ytagent.schemas import Summary
    from ytagent.store import Store

    leer = Store(tmp_path / "leer")
    video = store.load_video(VID)
    leer.save_video(video)
    with pytest.raises(mail.MailError, match="weder Kommentare noch eine Zusammenfassung"):
        mail.build(leer, VID, settings(leer))
    leer.save_summary(Summary(video_id=VID, summary="Worum es geht.", key_points=["Punkt"], created_at=datetime.now(UTC)))
    text = mail.build(leer, VID, settings(leer)).get_body("plain").get_content()
    assert "0 Kommentare" in text and "Worum es geht." in text and "Es gibt keine Kommentare." in text
