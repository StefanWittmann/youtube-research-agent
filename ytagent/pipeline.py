"""Die Kette als eine Funktion: abholen, zusammenfassen, einordnen, analysieren, Bericht.

Fester Ablauf in Code; Modelle laufen nur in den drei Agenten. Alles, was schon in der Ablage liegt, wird
wiederverwendet. Das Backend ruft die Kette als Auftrag im Hintergrund, progress meldet die Stufe.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .report import render_report
from .rules import code_labels, needs_model
from .stats import compute_stats
from .store import Store
from .youtube.comments import fetch_comments
from .youtube.limits import LimitGuard
from .youtube.meta import fetch_video
from .youtube.transcript import fetch_transcript

STAGES = ("abholen", "zusammenfassen", "einordnen", "analysieren", "bericht")


def run_pipeline(
    vid: str,
    store: Store,
    guard: LimitGuard,
    progress: Callable[[str, str], None] = lambda stage, text: None,
    model: Any = None,
    use_model: bool = True,
) -> dict:
    """Wertet ein Video ganz aus. use_model=False lässt die drei Modell-Schritte weg.
    Rückgabe: kurze Zahlen zum Ergebnis (alle aus Code)."""
    progress("abholen", "Metadaten, Transkript und Kommentare")
    video = fetch_video(vid, store, guard)
    transcript = fetch_transcript(vid, store, guard)
    comments = fetch_comments(vid, store, guard, video=video)

    summary = store.load_summary(vid)
    if use_model and transcript and not summary:
        from .agents.summary import summarize  # lädt pydantic-ai erst hier

        progress("zusammenfassen", f"Transkript mit {len(transcript.text)} Zeichen")
        summary = summarize(video, transcript, model=model, store=store)

    labels = store.load_labels(vid)
    store.append_labels(vid, [lb for lb in code_labels(comments) if lb.comment_id not in labels])
    todo = len(needs_model(comments, store.load_labels(vid)))
    if use_model and todo:
        from .agents.filter import label_video

        progress("einordnen", f"{todo} Kommentare")
        label_video(vid, store, model=model)
    labels = store.load_labels(vid)

    analysis = store.load_analysis(vid)
    if use_model and not analysis:
        from .agents.analysis import analyze

        progress("analysieren", "Fragen und Themenwünsche bündeln")
        analysis = analyze(video, comments, labels, transcript=transcript, summary=summary, model=model, store=store)

    progress("bericht", "Statistik und Bericht")
    stats = compute_stats(video, comments, labels)
    store.save_stats(stats)
    store.save_report(vid, render_report(video, stats, summary, analysis))
    return {
        "video": video.title,
        "kommentare": stats.comments_total,
        "ohne_einordnung": stats.unlabeled,
        "transkript": bool(transcript),
        "zusammenfassung": bool(summary),
        "analyse": bool(analysis),
    }
