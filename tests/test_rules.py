"""Erwähnungen aus Kommentartexten entfernen. Alle Namen sind erfunden."""

from ytagent import rules


def test_strip_mentions_ueberall_und_mit_unsichtbaren_zeichen():
    assert rules.strip_mentions("​@anna_1 stimmt, siehe @bernd.x dazu").split() == ["stimmt,", "siehe", "dazu"]
    assert rules.strip_mentions("Schreib an info@beispiel.de") == "Schreib an info@beispiel.de"


def test_strip_mentions_kennt_absender():
    names = frozenset({"anna_1", "max mustermann"})
    assert rules.strip_mentions("​@anna_1habe ich auch", names) == "habe ich auch"
    assert rules.strip_mentions("@Max Mustermann genau so", names) == "genau so"
    assert rules.strip_mentions("@fremdhabe ich auch", names) == "ich auch"
