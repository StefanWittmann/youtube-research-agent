"""Tests für die Kapitel aus der Videobeschreibung. Alle Beschreibungen sind erfunden."""

from __future__ import annotations

import pytest

from ytagent.chapters import from_description

GOOD = """Heute backen wir Brot. Mehr unter https://example.invalid/brot

Kapitel:
0:00 Einstieg
01:15 - Der Teig
(4:30) Backen & Abkühlen
1:02:03 Fazit
"""


def test_liest_zeitmarken_am_anfang_mit_titel():
    got = [(c.start, c.title) for c in from_description(GOOD, 4000)]
    assert got == [(0, "Einstieg"), (75, "Der Teig"), (270, "Backen & Abkühlen"), (3723, "Fazit")]


def test_liest_zeitmarken_am_ende_der_zeile():
    got = [(c.start, c.title) for c in from_description("Einstieg 0:00\nTeig – 1:15\nBacken: 4:30")]
    assert got == [(0, "Einstieg"), (75, "Teig"), (270, "Backen")]


@pytest.mark.parametrize("text", [
    None, "", "Nur Text ohne Marken.",
    "0:00 Einstieg\n1:15 Teig",                      # weniger als drei
    "0:10 Einstieg\n1:15 Teig\n4:30 Backen",         # beginnt nicht bei 0:00
    "0:00 Einstieg\n4:30 Backen\n1:15 Teig",         # nicht aufsteigend
    "0:00 Einstieg\n0:05 Teig\n4:30 Backen",         # Kapitel unter 10 Sekunden
    "0:00\n1:15\n4:30",                              # Marken ohne Titel
    "Um 12:30 Uhr geht es los, 0:00 ist Mitternacht und 4:30 früh.",  # Marken mitten im Satz
])
def test_ungueltige_beschreibung_gibt_keine_kapitel(text):
    assert from_description(text) == []


def test_marke_hinter_dem_videoende_macht_die_liste_ungueltig():
    assert from_description(GOOD, 600) == [] and len(from_description(GOOD, 0)) == 4
