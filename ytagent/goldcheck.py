"""Misst den Filter-Agenten am handbeschrifteten Prüfsatz (data/gold/gold.json, nicht im Git).

Jeder Eintrag: video, id, teil ("einstellen" oder "pruefen"), gold (Hauptkategorie), auch_ok (vertretbare Alternativen).
Am Teil "einstellen" darf die Anleitung nachgestellt werden; "pruefen" bleibt unberührt und liefert die Zahl, die gilt.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

from .agents.filter import classify
from .store import Store

INHALT = {"frage", "beitrag", "themenwunsch"}  # was der Auftraggeber sehen will
AUSSORTIERT = {"dank_lob", "spam", "sonstiges"}  # was aus der Auswertung fällt


def run(store: Store, teil: str, model=None, batch_size: int = 25) -> dict:
    gold = [g for g in json.loads((store.root / "gold" / "gold.json").read_text(encoding="utf-8")) if g["teil"] == teil]
    by_video: dict[str, list[dict]] = defaultdict(list)
    for g in gold:
        by_video[g["video"]].append(g)
    pred: dict[str, str] = {}
    start = time.time()
    for vid, items in by_video.items():
        by_id = {c.id: c for c in store.load_comments(vid)}
        todo = [by_id[g["id"]] for g in items]
        for lb in classify(store.load_video(vid), todo, by_id, model=model, summary=store.load_summary(vid),
                           batch_size=batch_size):
            pred[lb.comment_id] = lb.category.value
    rows = [{**g, "modell": pred.get(g["id"])} for g in gold]
    n = len(rows)
    lost = [r for r in rows if r["gold"] in INHALT and r["modell"] in AUSSORTIERT and r["modell"] not in r["auch_ok"]]
    kept = [r for r in rows if r["gold"] == "dank_lob" and r["modell"] in INHALT and r["modell"] not in r["auch_ok"]]
    inhalt = sum(1 for r in rows if r["gold"] in INHALT)
    return {
        "teil": teil, "kommentare": n, "sekunden": round(time.time() - start, 1),
        "ohne_antwort": sum(1 for r in rows if r["modell"] is None),
        "genau_gleich": sum(1 for r in rows if r["modell"] == r["gold"]),
        "vertretbar": sum(1 for r in rows if r["modell"] == r["gold"] or r["modell"] in r["auch_ok"]),
        "inhalt_gesamt": inhalt, "inhalt_verloren": len(lost), "dank_als_inhalt": len(kept),
        "verwechslungen": Counter(f'{r["gold"]} -> {r["modell"]}' for r in rows
                                  if r["modell"] != r["gold"] and r["modell"] not in r["auch_ok"]).most_common(),
        "zeilen": rows,
    }


def show(result: dict, details: bool = True) -> str:
    r, n = result, result["kommentare"]
    out = [f'Teil „{r["teil"]}“: {n} Kommentare in {r["sekunden"]} s, ohne Antwort des Modells: {r["ohne_antwort"]}',
           f'Genau wie der Prüfsatz: {r["genau_gleich"]} von {n}. Vertretbar (Haupt- oder Alternativkategorie): '
           f'{r["vertretbar"]} von {n}.',
           f'Inhalt fälschlich aussortiert (Frage, Beitrag, Themenwunsch als Dank, Spam oder Sonstiges): '
           f'{r["inhalt_verloren"]} von {r["inhalt_gesamt"]}.',
           f'Dank oder Lob fälschlich als Inhalt: {r["dank_als_inhalt"]}.',
           "Verwechslungen: " + ", ".join(f"{k} ({v})" for k, v in r["verwechslungen"])]
    if details:
        for z in r["zeilen"]:
            if z["modell"] != z["gold"] and z["modell"] not in z["auch_ok"]:
                out.append(f'  {z["nr"]:3d} {z["gold"]} -> {z["modell"]}: {z["text"][:110]}')
    return "\n".join(out)
