"""Befehlszeile: uv run ytagent <befehl> <url>. Dünne Schicht über den Bausteinen; ein LimitGuard je Lauf."""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from .config import Settings  # noqa: E402
from .net.reconnect import reconnect, reconnect_status  # noqa: E402
from .report import render_report  # noqa: E402
from .rules import code_labels, needs_model  # noqa: E402
from .stats import compute_stats  # noqa: E402
from .store import Store, video_id  # noqa: E402
from .youtube.comments import estimate_refresh, estimate_units, fetch_comments, refresh_comments  # noqa: E402
from .youtube.limits import IpBlocked, LimitGuard, QuotaExceeded, QuotaStop  # noqa: E402
from .youtube.meta import fetch_video  # noqa: E402
from .youtube.transcript import fetch_transcript  # noqa: E402


def _ask(text: str) -> bool:
    """Rückfrage im Terminal; ohne Terminal gilt Nein."""
    if not sys.stdin.isatty():
        return False
    return input(f"{text}\nNeuverbindung auslösen? [j/N] ").strip().lower() in ("j", "ja")


def _guard(store: Store, settings: Settings) -> LimitGuard:
    def on_ip_block() -> bool:
        result = reconnect(store, settings, confirm=_ask)
        print(f"Neuverbindung: {result.skipped or ('neue IP' if result.changed else 'IP unverändert')}")
        return result.changed

    return LimitGuard(store, settings, on_ip_block=on_ip_block)


def cmd_fetch(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    guard = _guard(store, settings)
    video = fetch_video(vid, store, guard)
    state = store.load_comment_state(vid)
    if not state.complete and not state.disabled:
        need, used = estimate_units(video), guard.status()
        print(f"Voranschlag: etwa {need} Einheiten für {video.comment_count} Kommentare "
              f"(heute verbraucht {used['used']} von {used['limit']}, Halt bei {used['stop_at']}).")
    transcript = fetch_transcript(vid, store, guard)
    comments = fetch_comments(vid, store, guard, video=video)
    top = sum(1 for c in comments if not c.is_reply)
    print(f"{video.title} ({video.channel})")
    print(f"Transkript: {f'{len(transcript.text)} Zeichen, {transcript.language}' if transcript else 'keines'}")
    print(f"Kommentare: {len(comments)} in der Ablage ({top} oberste, {len(comments) - top} Antworten); "
          f"API meldet {video.comment_count}.")


def cmd_summary(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    from .agents.summary import summarize  # lädt pydantic-ai erst hier

    video, transcript = store.load_video(vid), store.load_transcript(vid)
    if not video or not transcript:
        raise SystemExit("Metadaten oder Transkript fehlen in der Ablage: zuerst `ytagent fetch`.")
    s = summarize(video, transcript, store=store, force=a.force)
    print(s.summary, "", *[f"- {k}" for k in s.key_points], sep="\n")


def cmd_filter(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    comments, labels = store.load_comments(vid), store.load_labels(vid)
    new = [lb for lb in code_labels(comments) if lb.comment_id not in labels]
    store.append_labels(vid, new)
    labels = store.load_labels(vid)
    print(f"Per Code eingeordnet: {len(new)} neu, {len(labels)} gesamt. "
          f"Noch ohne Einordnung (für das Filter-Modell): {len(needs_model(comments, labels))}.")
    if getattr(a, "model", False):
        from .agents.filter import label_video  # lädt pydantic-ai erst hier

        done, rest = label_video(vid, store)
        print(f"Vom Modell eingeordnet: {done}. Weiterhin ohne Einordnung: {rest}.")


def cmd_analyze(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    from .agents.analysis import analyze  # lädt pydantic-ai erst hier

    video = store.load_video(vid)
    if not video:
        raise SystemExit("Metadaten fehlen in der Ablage: zuerst `ytagent fetch`.")
    an = analyze(video, store.load_comments(vid), store.load_labels(vid), transcript=store.load_transcript(vid),
                 summary=store.load_summary(vid), store=store, force=a.force)
    offen = [t for t in an.question_topics if t.answered is None or t.answered.value != "ja"]
    print(f"Fragen-Themen: {len(an.question_topics)}, davon offen: {len(offen)}. Wunsch-Themen: {len(an.wish_topics)}.")
    for t in offen:
        print(f"- {t.title} ({t.count} Fragen, {t.answered.value if t.answered else 'nicht geprüft'})")


def cmd_report(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    video = store.load_video(vid)
    if not video:
        raise SystemExit("Metadaten fehlen in der Ablage: zuerst `ytagent fetch`.")
    stats = compute_stats(video, store.load_comments(vid), store.load_labels(vid))
    store.save_stats(stats)
    path = store.save_report(vid, render_report(video, stats, store.load_summary(vid), store.load_analysis(vid)))
    print(f"Statistik: {store.path(vid, 'stats.json')}\nBericht:   {path}")


def cmd_nachladen(vid: str, store: Store, settings: Settings, a: argparse.Namespace,
                  ask=input, tty: bool | None = None) -> bool:
    """Kommentare eines schon abgeholten Videos neu holen (neue Kommentare, neue Likes). Nennt die Kosten und fragt
    am Terminal; ohne Terminal nur mit --ja. Rückgabe: ob sich etwas geändert hat."""
    video = store.load_video(vid)
    if not video or not store.load_comment_state(vid).complete:
        raise SystemExit("Das Video ist noch nicht vollständig abgeholt: zuerst `ytagent fetch` oder `ytagent run`.")
    guard = _guard(store, settings)
    st = guard.status()
    print(f"Nachladen: etwa {estimate_refresh(video)} Einheiten für {video.comment_count} Kommentare (Stand "
          f"{video.fetched_at:%d.%m.%Y}; heute verbraucht {st['used']} von {st['limit']}, Halt bei {st['stop_at']}).")
    tty = sys.stdin.isatty() if tty is None else tty
    if not a.ja:
        if not tty:
            raise SystemExit("Ohne Terminal lädt der Befehl nur mit --ja nach.")
        if ask("Kommentare nachladen? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            raise SystemExit("Nicht nachgeladen.")
    r = refresh_comments(vid, store, guard)
    print(f"Kommentare: vorher {r.before}, jetzt {r.after} in der Ablage (API meldet {r.api_count}). "
          f"Neu: {r.new}, geändert (Likes, Antworten, Text): {r.changed}, nicht mehr geliefert: {r.missing}. "
          f"Verbraucht: {r.units} Einheiten.")
    if r.disabled:
        print("Kommentare sind am Video inzwischen abgeschaltet; die Ablage bleibt, wie sie war.")
    return r.any_change


def cmd_run(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    changed = False
    if getattr(a, "nachladen", False) and store.load_comment_state(vid).complete:
        changed = cmd_nachladen(vid, store, settings, a)
    cmd_fetch(vid, store, settings, a)
    if a.summary:
        cmd_summary(vid, store, settings, a)
    cmd_filter(vid, store, settings, a)
    if a.model:
        # Die Analyse merkt neue Labels und Likes nicht von selbst: nach einer Änderung neu rechnen.
        cmd_analyze(vid, store, settings, argparse.Namespace(**{**vars(a), "force": a.force or changed}))
    cmd_report(vid, store, settings, a)
    mail_after_run(vid, store, settings, a)


def mail_after_run(vid: str, store: Store, settings: Settings, a: argparse.Namespace,
                   ask=input, tty: bool | None = None) -> None:
    """Am Ende von run: Am Terminal wird gefragt, ob der Bericht per Mail rausgeht. Ohne Terminal entscheidet
    MAIL_AUTO. --mail sendet ohne Frage, --no-mail sendet nie."""
    from . import mail

    if a.no_mail or not mail.ready(settings):
        return
    tty = sys.stdin.isatty() if tty is None else tty
    if a.mail:
        send = True
    elif tty:
        send = ask(f"Bericht per E-Mail an {settings.mail_to} senden? [j/N] ").strip().lower() in ("j", "ja", "y", "yes")
    else:
        send = settings.mail_auto
    if send:
        cmd_mail(vid, store, settings, a)
    else:
        print("Bericht nicht per E-Mail gesendet.")


def cmd_mail(vid: str, store: Store, settings: Settings, a: argparse.Namespace) -> None:
    from . import mail

    try:
        print(f"Bericht gesendet an {mail.send_report(store, vid, settings)}.")
    except mail.MailError as e:
        raise SystemExit(str(e)) from None


def cmd_goldcheck(store: Store, a: argparse.Namespace) -> None:
    from . import goldcheck

    print(goldcheck.show(goldcheck.run(store, a.teil)))


def cmd_suche(store: Store, settings: Settings, a: argparse.Namespace, ask=input, tty: bool | None = None) -> None:
    """Themensuche: nennt die Kosten, fragt am Terminal nach, sucht, beurteilt und zeigt die Auswahl."""
    from .schemas import SearchTerm
    from .themensuche import Criteria, estimate, run_search

    terms = [SearchTerm(text=t, language="en") for t in a.en] + [SearchTerm(text=t, language="de") for t in a.de]
    if not terms:
        raise SystemExit("Mindestens einen Suchbegriff angeben: --en \"...\" oder --de \"...\".")
    criteria = Criteria(days=a.tage, min_comments=a.min_kommentare)
    guard = LimitGuard(store, settings)
    est = estimate(guard, terms, criteria)
    print(f"Kosten: bis zu {est['einheiten']} Einheiten (heute verbraucht {est['heute_verbraucht']} von "
          f"{est['schwelle']}).")
    tty = sys.stdin.isatty() if tty is None else tty
    if est["einheiten"] and not a.ja:
        if not tty:
            raise SystemExit("Ohne Terminal sucht der Befehl nur mit --ja.")
        if ask("Suche starten? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            raise SystemExit("Nicht gesucht.")
    result = run_search(a.thema, terms, guard, criteria, progress=print)
    print(f"\nVerbraucht: {result.units} Einheiten.")
    for step, n in result.funnel.items():
        print(f"{n:6d}  {step}")
    print()
    for v in result.selected:
        print(f"{v.comment_count:5d} Komm. {v.comments_per_day:6.1f}/Tag {v.comments_per_1000_views:6.1f}/1000 Aufr. "
              f"{v.seconds // 60:3d} min {v.spoken_language}  https://www.youtube.com/watch?v={v.id}  {v.channel}: {v.title}")
    if not result.selected:
        print("Kein Video erfüllt alle Kriterien.")


def cmd_beobachten(store: Store, settings: Settings, a: argparse.Namespace, ask=input,
                   tty: bool | None = None) -> None:
    """Kanal-Beobachtung: nennt die Kosten, fragt am Terminal nach, misst den Schwung und zeigt die Themen."""
    from .beobachtung import WatchCriteria, estimate, run_watch
    from .youtube.channels import load_channels

    guard = LimitGuard(store, settings)
    est = estimate(guard, load_channels(guard))
    print(f"Kosten: bis zu {est['einheiten']} Einheiten (heute verbraucht {est['heute_verbraucht']} von "
          f"{est['schwelle']}).")
    tty = sys.stdin.isatty() if tty is None else tty
    if est["einheiten"] and not a.ja:
        if not tty:
            raise SystemExit("Ohne Terminal beobachtet der Befehl nur mit --ja.")
        if ask("Beobachtung starten? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            raise SystemExit("Nicht beobachtet.")
    r = run_watch(guard, WatchCriteria(new_days=a.tage, factor=a.faktor, min_comments=a.min_kommentare), progress=print)
    print(f"\nVerbraucht: {r.units} Einheiten. {r.channels} Kanäle, {r.videos_checked} Videos, "
          f"{len(r.outliers)} Ausreißer (ab {r.factor:g}-fach, höchstens {r.new_days} Tage alt, ab {r.min_comments} "
          "Kommentaren).")
    if r.no_baseline:
        print("Ohne Normalwert (zu wenig ältere Videos): " + ", ".join(r.no_baseline))
    for f in r.failed:
        print(f"Nicht abrufbar: {f}")
    if not r.grouped:
        print("Der Themen-Agent hat keine gültige Bündelung geliefert; jedes Video steht für sich.")
    by_id = {v.id: v for v in r.outliers}
    for t in r.topics:
        print(f"\n{t.title}  ({t.videos} Videos, {t.channels} Kanäle, bis {t.best_factor:g}-fach, {t.comments} Kommentare)")
        for vid in t.video_ids:
            v = by_id[vid]
            fach = ["    – " if f is None else f"{f:5.1f}x" for f in (v.views_factor, v.comments_factor)]
            print(f"  {fach[0]} Aufr. {fach[1]} Komm. {v.age_days:4.0f} T  "
                  f"https://www.youtube.com/watch?v={v.id}  {v.channel}: {v.title}")
    if not r.topics:
        print("Kein Video läuft gerade deutlich besser als sonst.")


def cmd_kanal(store: Store, settings: Settings, a: argparse.Namespace, session=None) -> None:
    """Trägt Kanäle über ihren Handle in die Kanalliste der Beobachtung ein (1 Einheit je neuem Handle)."""
    import requests

    from .youtube.channels import add_channel

    guard = LimitGuard(store, settings)
    session = session or requests.Session()
    failed = 0
    for text in a.handles:
        try:
            entry, new = add_channel(guard, text, a.sprache, session)
        except ValueError as e:
            failed += 1
            print(f"Nicht eingetragen: {e}")
            continue
        print(f"{'Eingetragen' if new else 'Schon in der Liste'}: {entry['name']} ({entry['id']}, {entry['sprache']})")
    st = guard.status()
    print(f"Heute verbraucht: {st['used']} von {st['stop_at']} Einheiten.")
    if failed:
        raise SystemExit(1)


def cmd_eigen(store: Store, a: argparse.Namespace) -> None:
    """Trägt eigene Videos in die Liste ein oder nimmt sie heraus. Ohne Netz; geladen wird mit `ytagent eigene`."""
    from . import eigene

    for text in a.urls:
        vid = video_id(text)
        if a.entfernen:
            print(f"{'Aus der Liste genommen' if eigene.remove(store, vid) else 'Stand nicht in der Liste'}: {vid}")
        else:
            print(f"{'Eingetragen' if eigene.add(store, vid) else 'Schon in der Liste'}: {vid}")
    print(f"Eigene Videos in der Liste: {len(eigene.load(store))}. Laden und nachladen: `ytagent eigene`.")


def cmd_eigene(store: Store, settings: Settings, a: argparse.Namespace, ask=input, tty: bool | None = None,
               smtp=None) -> None:
    """Eigene Videos laden und nachladen, getrennt vom Nachtlauf.

    Ohne Schalter: jedes Video der Liste abholen (beim ersten Mal) oder Kommentare nachladen, per Code einordnen und
    den Bericht neu schreiben. Kein Modell. Gibt es neue Kommentare oder fehlt die Zusammenfassung, wird das Video
    zur Auswertung vorgemerkt. Am Ende geht der Stand (Aufrufe, Kommentare, Zuwachs) als kurze Mail raus, auch wenn
    sich nichts getan hat: am Terminal nach Rückfrage, sonst nach MAIL_AUTO; --mail und --no-mail entscheiden fest.
    --offen: nur melden, ob eine Auswertung aussteht (Rückgabe 0 = ja, 1 = nein), für den Zeitplan.
    --auswerten: die vorgemerkten Videos mit dem Modell zusammenfassen, einordnen, analysieren; Mail wie bei `run`."""
    from datetime import UTC, datetime

    from . import eigene, mail

    videos = eigene.load(store)
    if not videos:
        raise SystemExit("Die Liste der eigenen Videos ist leer: zuerst `ytagent eigen <url>`.")
    if a.offen:
        offen = eigene.pending(store)
        print(f"Auswertung steht aus bei: {', '.join(offen)}" if offen else "Keine Auswertung offen.")
        raise SystemExit(0 if offen else 1)
    if a.auswerten:
        offen = eigene.pending(store)
        if not offen:
            print("Keine Auswertung offen.")
            return
        for vid in offen:
            print(f"--- {vid}")
            b = argparse.Namespace(**{**vars(a), "model": True, "force": False})
            if not store.load_summary(vid):
                cmd_summary(vid, store, settings, b)
            cmd_filter(vid, store, settings, b)
            cmd_analyze(vid, store, settings, argparse.Namespace(**{**vars(b), "force": True}))
            cmd_report(vid, store, settings, b)
            mail_after_run(vid, store, settings, b, ask=ask, tty=tty)
            eigene.mark(store, vid, auswerten=False)
        return
    guard = _guard(store, settings)
    fertig = [v["id"] for v in videos if store.load_video(v["id"]) and store.load_comment_state(v["id"]).complete]
    kosten = sum(estimate_refresh(store.load_video(vid)) for vid in fertig)
    st = guard.status()
    print(f"Eigene Videos: {len(videos)}, davon {len(videos) - len(fertig)} noch abzuholen. Nachladen kostet etwa "
          f"{kosten} Einheiten (heute verbraucht {st['used']} von {st['limit']}, Halt bei {st['stop_at']}).")
    tty = sys.stdin.isatty() if tty is None else tty
    if not a.ja:
        if not tty:
            raise SystemExit("Ohne Terminal lädt der Befehl nur mit --ja.")
        if ask("Eigene Videos laden und nachladen? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            raise SystemExit("Nicht geladen.")
    b = argparse.Namespace(**{**vars(a), "model": False, "force": False})
    for vid in [v["id"] for v in videos]:
        print(f"--- {vid}")
        neu = 0
        if vid in fertig:
            r = refresh_comments(vid, store, guard)
            neu = r.new
            print(f"Kommentare: vorher {r.before}, jetzt {r.after}. Neu: {r.new}, geändert: {r.changed}. "
                  f"Verbraucht: {r.units} Einheiten.")
        else:
            cmd_fetch(vid, store, settings, b)
        cmd_filter(vid, store, settings, b)
        cmd_report(vid, store, settings, b)
        felder = {"geladen": datetime.now(UTC).isoformat(timespec="seconds")}
        if neu or not store.load_summary(vid):
            felder["auswerten"] = True
        eigene.mark(store, vid, **felder)
        video = store.load_video(vid)
        if video:
            eigene.note(store, vid, video.view_count, video.comment_count, datetime.now().date().isoformat())
    subject, text, figures = eigene.stand(store)
    print("\n" + subject)
    if a.no_mail or not mail.ready(settings):
        send = False
    elif a.mail:
        send = True
    elif tty:
        send = ask("Stand per Mail senden? [j/N] ").strip().lower() in ("j", "ja", "y", "yes")
    else:
        send = settings.mail_auto
    if send:
        try:
            mail.send_digest(store, subject, text, figures, settings, smtp=smtp, log_id="eigene")
            print("Stand gemailt.")
        except mail.MailError as e:
            print(f"Nicht gemailt: {e}")
    offen = eigene.pending(store)
    print(f"Auswertung mit dem Modell steht aus bei: {', '.join(offen)} (`ytagent eigene --auswerten`)." if offen
          else "Nichts Neues auszuwerten.")


def cmd_nacht(store: Store, settings: Settings, a: argparse.Namespace, ask=input, tty: bool | None = None,
              probe=None, smtp=None) -> None:
    """Nachtlauf: Beobachtung, Top-Themen auswerten, Übersicht; mailt ohne Terminal nach MAIL_AUTO."""
    from . import mail
    from .api.health import _model, model_ids
    from .beobachtung import WatchCriteria, estimate
    from .nacht import NightPlan, digest_file, figures, run_night
    from .youtube.channels import load_channels

    def log(**line) -> None:
        from datetime import UTC, datetime

        store.root.mkdir(parents=True, exist_ok=True)
        with (store.root / "nacht.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"zeit": datetime.now(UTC).isoformat(timespec="seconds"), **line}, ensure_ascii=False) + "\n")

    _, problem = _model(settings, probe or model_ids)
    if problem:
        log(ok=False, fehler=problem)
        raise SystemExit(f"Nachtlauf nicht gestartet: {problem}")
    guard = LimitGuard(store, settings)
    if digest_file(guard).exists() and not a.erneut:  # YouTube-Tag (Pazifik) schon ausgewertet: keine zweite Mail
        log(ok=True, uebersprungen="Übersicht für diesen Tag liegt schon vor")
        print(f"Übersicht für diesen Tag liegt schon vor: {digest_file(guard)} (--erneut für einen neuen Lauf).")
        return
    est = estimate(guard, load_channels(guard))
    tty = sys.stdin.isatty() if tty is None else tty
    print(f"Beobachtung kostet bis zu {est['einheiten']} Einheiten, dazu die Auswertung von bis zu {a.themen} Videos "
          f"(heute verbraucht {est['heute_verbraucht']} von {est['schwelle']}).")
    if not a.ja:
        if not tty:
            raise SystemExit("Ohne Terminal läuft der Nachtlauf nur mit --ja.")
        if ask("Nachtlauf starten? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            raise SystemExit("Nicht gestartet.")
    plan = NightPlan(topics=a.themen, watch=WatchCriteria(min_comments=a.min_kommentare))
    text, watch, done = run_night(store, guard, plan, progress=print)
    print("\n" + text)
    if a.no_mail:
        send = False
    elif a.mail:
        send = True
    elif tty:
        send = mail.ready(settings) and ask("Übersicht per Mail senden? [j/N] ").strip().lower() in ("j", "ja")
    else:
        send = settings.mail_auto
    sent, error = "", ""
    if send:
        try:
            sent = mail.send_digest(store, f"Themen der Nacht: {watch.topics[0].title if watch.topics else 'nichts Neues'}",
                                    text, figures(watch, done), settings, smtp=smtp)
            print("Übersicht gemailt.")
        except mail.MailError as e:
            error = str(e)
            print(f"Nicht gemailt: {e}")
    log(ok=True, einheiten=watch.units, ausreisser=len(watch.outliers), themen=len(watch.topics),
        ausgewertet=sum(1 for e in done if not e.error), gemailt=bool(sent), mail_fehler=error)


def cmd_limits(store: Store, settings: Settings) -> None:
    out = {"youtube": LimitGuard(store, settings).status(), "neuverbindung": reconnect_status(store, settings)}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def serve_guard(host: str, settings: Settings) -> None:
    """Ohne Schlüssel hört das Backend nur auf den eigenen Rechner; für jede andere Adresse muss ein Token gelten."""
    import ipaddress

    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if not local and not settings.api_key:
        raise SystemExit(f"Für --host {host} muss YTAGENT_API_KEY gesetzt sein: Ohne Schlüssel wäre das Backend für "
                         "jeden im Netz offen (Aufträge, Kommentare, Mail-Versand). Schlüssel erzeugen: "
                         "python -c \"import secrets; print(secrets.token_urlsafe(32))\"")


def cmd_serve(a: argparse.Namespace) -> None:
    import uvicorn

    from .api.app import create_app  # lädt FastAPI und pydantic-ai erst hier

    serve_guard(a.host, Settings())
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


def cmd_chat(a: argparse.Namespace) -> None:
    from . import chat_client

    chat_client.loop(a.url, watch=5.0, key=Settings().api_key)


COMMANDS = {"fetch": cmd_fetch, "summary": cmd_summary, "filter": cmd_filter, "analyze": cmd_analyze,
            "report": cmd_report, "run": cmd_run, "mail": cmd_mail, "nachladen": cmd_nachladen}


def main() -> None:
    ap = argparse.ArgumentParser(prog="ytagent", description="YouTube-Research-Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    helps = {"fetch": "Metadaten, Transkript und alle Kommentare holen (erst Ablage, dann Netz)",
             "summary": "Video zusammenfassen (ruft das Modell)",
             "filter": "Kommentare per Code einordnen (leer, Kanal); mit --model den Rest vom Filter-Agenten",
             "analyze": "Fragen und Themenwünsche zu Themen bündeln, offene Fragen finden (ruft das Modell)",
             "report": "Statistik rechnen und Bericht schreiben",
             "run": "fetch, filter, report; mit --summary und --model auch die Modell-Schritte; fragt am Ende nach der Mail",
             "mail": "Bericht aus der Ablage per E-Mail an MAIL_TO senden",
             "nachladen": "Kommentare eines abgeholten Videos neu holen: neue Kommentare und Likes (Kosten wie beim Abholen, fragt)"}
    for name, text in helps.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("url", help="YouTube-Adresse oder Video-ID")
        p.add_argument("--force", action="store_true", help="Zusammenfassung bzw. Analyse neu erzeugen")
        if name == "run":
            p.add_argument("--summary", action="store_true", help="auch zusammenfassen (ruft das Modell)")
            p.add_argument("--mail", action="store_true", help="Bericht am Ende ohne Rückfrage per E-Mail senden")
            p.add_argument("--no-mail", action="store_true", help="Bericht nicht senden und nicht fragen")
            p.add_argument("--nachladen", action="store_true", help="vorher Kommentare neu holen (neue Kommentare, Likes); fragt")
        if name in ("run", "nachladen"):
            p.add_argument("--ja", action="store_true", help="Nachladen ohne Rückfrage")
        if name in ("run", "filter"):
            p.add_argument("--model", action="store_true", help="übrige Kommentare vom Filter-Agenten einordnen lassen; bei run auch die Analyse")
    sub.add_parser("limits", help="Stand von Tagesbudget, Sperren und Neuverbindungen")
    q = sub.add_parser("suche", help="Themensuche: Videos zu einem Thema finden (100 Einheiten je Begriff, ruft das Modell)")
    q.add_argument("thema", help="Thema in eigenen Worten; danach urteilt der Relevanz-Agent")
    q.add_argument("--en", action="append", default=[], help="englischer Suchbegriff (mehrfach)")
    q.add_argument("--de", action="append", default=[], help="deutscher Suchbegriff (mehrfach)")
    q.add_argument("--tage", type=int, default=90, help="höchstens so alt (Vorgabe 90)")
    q.add_argument("--min-kommentare", type=int, default=20, help="mindestens so viele Kommentare (Vorgabe 20)")
    q.add_argument("--ja", action="store_true", help="ohne Rückfrage suchen")
    b = sub.add_parser("beobachten", help="Kanal-Beobachtung: was läuft gerade besser als sonst? (2 Einheiten je Kanal, ruft das Modell)")
    b.add_argument("--tage", type=int, default=14, help="als neu gilt, was höchstens so alt ist (Vorgabe 14)")
    b.add_argument("--faktor", type=float, default=2.0, help="Ausreißer ab diesem Vielfachen des Kanal-Medians (Vorgabe 2)")
    b.add_argument("--min-kommentare", type=int, default=20, help="Ausreißer nur ab so vielen Kommentaren (Vorgabe 20)")
    b.add_argument("--ja", action="store_true", help="ohne Rückfrage beobachten")
    k = sub.add_parser("kanal", help="Kanäle per @handle in die Beobachtungsliste eintragen (1 Einheit je Kanal)")
    k.add_argument("handles", nargs="+", help="@handle oder Kanal-Adresse")
    k.add_argument("--sprache", choices=["de", "en"], default="en", help="Sprache des Kanals (Vorgabe en)")
    n = sub.add_parser("nacht", help="Nachtlauf: Beobachtung, Top-Themen auswerten, Übersicht mailen (ruft das Modell)")
    n.add_argument("--themen", type=int, default=3, help="so viele Themen bekommen ein ausgewertetes Video (Vorgabe 3)")
    n.add_argument("--min-kommentare", type=int, default=20, help="Ausreißer nur ab so vielen Kommentaren (Vorgabe 20)")
    n.add_argument("--ja", action="store_true", help="ohne Rückfrage starten (für den Zeitplan)")
    n.add_argument("--mail", action="store_true", help="Übersicht ohne Rückfrage mailen")
    n.add_argument("--no-mail", action="store_true", help="nicht mailen und nicht fragen")
    n.add_argument("--erneut", action="store_true", help="auch wenn es für diesen Tag schon eine Übersicht gibt")
    e = sub.add_parser("eigen", help="eigene Videos in die Liste für das tägliche Laden eintragen (ohne Netz)")
    e.add_argument("urls", nargs="+", help="YouTube-Adressen oder Video-IDs")
    e.add_argument("--entfernen", action="store_true", help="aus der Liste nehmen (die Daten bleiben in der Ablage)")
    o = sub.add_parser("eigene", help="eigene Videos laden und nachladen; mit --auswerten das Modell auf Neues ansetzen")
    o.add_argument("--ja", action="store_true", help="ohne Rückfrage laden (für den Zeitplan)")
    o.add_argument("--offen", action="store_true", help="nur melden, ob eine Auswertung aussteht (Rückgabe 0 = ja)")
    o.add_argument("--auswerten", action="store_true", help="vorgemerkte Videos mit dem Modell auswerten (ruft das Modell)")
    o.add_argument("--mail", action="store_true", help="ohne Rückfrage mailen (Stand bzw. Bericht nach der Auswertung)")
    o.add_argument("--no-mail", action="store_true", help="nicht mailen und nicht fragen")
    g = sub.add_parser("goldcheck", help="Filter-Agenten am Prüfsatz messen (ruft das Modell)")
    g.add_argument("teil", choices=["einstellen", "pruefen"])
    s = sub.add_parser("serve", help="Backend starten (FastAPI, Chat OpenAI-kompatibel unter /v1)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8100)
    c = sub.add_parser("chat", help="Chat im Terminal gegen das Backend (ruft das Modell)")
    c.add_argument("--url", default=(os.environ.get("YTAGENT_URL") or "http://127.0.0.1:8100"))
    a = ap.parse_args()
    if a.cmd == "serve":
        return cmd_serve(a)
    if a.cmd == "chat":
        return cmd_chat(a)
    settings = Settings()
    store = Store(settings.data_dir)
    if a.cmd == "limits":
        return cmd_limits(store, settings)
    if a.cmd == "goldcheck":
        return cmd_goldcheck(store, a)
    try:
        if a.cmd == "suche":
            return cmd_suche(store, settings, a)
        if a.cmd == "beobachten":
            return cmd_beobachten(store, settings, a)
        if a.cmd == "kanal":
            return cmd_kanal(store, settings, a)
        if a.cmd == "nacht":
            return cmd_nacht(store, settings, a)
        if a.cmd == "eigen":
            return cmd_eigen(store, a)
        if a.cmd == "eigene":
            return cmd_eigene(store, settings, a)
        COMMANDS[a.cmd](video_id(a.url), store, settings, a)
    except QuotaStop as e:
        raise SystemExit(f"Angehalten, eigene Budget-Schwelle erreicht: {e}")
    except QuotaExceeded as e:
        raise SystemExit(f"Tageskontingent der YouTube-API erschöpft; der Stand ist gespeichert: {e}")
    except IpBlocked as e:
        raise SystemExit(f"IP-Sperre bei YouTube bleibt bestehen; später erneut versuchen: {e}")
    except Exception as e:  # Modell liefert auch nach Nachbesserungen nichts Brauchbares
        if type(e).__name__ != "UnexpectedModelBehavior":
            raise
        raise SystemExit(f"Das Modell hat keine gültige Ausgabe geliefert; nichts gespeichert: {e}")


if __name__ == "__main__":
    main()
