"""Für alle Tests: Kein Test darf eine echte Mail senden, und kein Schlüssel aus der .env des Rechners gilt."""

import smtplib

import pytest


@pytest.fixture(autouse=True)
def no_real_mail(monkeypatch):
    for name in ("MAIL_TO", "MAIL_USER", "MAIL_PASSWORD", "MAIL_FROM_NAME", "MAIL_AUTO", "YTAGENT_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def fail(*a, **k):
        raise AssertionError("smtplib.SMTP darf im Test nicht geöffnet werden")

    monkeypatch.setattr(smtplib, "SMTP", fail)


@pytest.fixture(autouse=True)
def no_real_model_server(monkeypatch):
    """/health fragt sonst den echten Modell-Server nach seiner Modell-Liste."""
    from ytagent.api import app

    def offline(url, key):
        raise ConnectionError("im Test gibt es keinen Modell-Server")

    monkeypatch.setattr(app, "model_ids", offline)
