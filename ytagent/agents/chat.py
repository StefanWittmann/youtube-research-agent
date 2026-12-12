"""Gesprächs-Agent: nimmt Aufträge und Fragen in normaler Sprache an und ruft die Bausteine als Werkzeuge.

Das Modell entscheidet nur, welches Werkzeug passt, und formuliert die Antwort. Jede Zahl, jedes Zitat und jeder
Stand kommt aus einem Werkzeug, also aus Code und Ablage. Werkzeuge geben nie Autorennamen heraus.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    FunctionToolCallEvent, FunctionToolResultEvent, ModelMessage, ModelRequest, ModelResponse, PartDeltaEvent, PartStartEvent,
    SystemPromptPart, TextPart, TextPartDelta, UserPromptPart,
)

from .. import config
from ..api.jobs import JobManager
from ..schemas import Category, ChannelWatch, SearchTerm, Topic, TopicSearch
from ..rules import author_names, strip_mentions
from ..report import render_report
from ..stats import compute_stats
from ..store import Store, comment_url, video_id
from ..youtube.limits import LimitGuard

TEXT_CHARS = 300  # so viel von einem Kommentar sieht das Modell
MAX_COMMENTS = 20

INSTRUCTIONS = """\
Du bist der Gesprächs-Agent eines YouTube-Research-Werkzeugs. Der Nutzer wertet Videos aus, um Ideen für eigene
Inhalte zu finden: Was fragen die Leute, was wünschen sie sich, was tragen sie bei.

Regeln:
- Antworte auf Deutsch, knapp und sachlich.
- Jede Zahl, jedes Zitat und jede Aussage über ein Video stammt aus einem Werkzeug. Erfinde nichts. Liefert ein
  Werkzeug nichts, sag das.
- Rechne nicht selbst: Nenne nur Zahlen, die ein Werkzeug so geliefert hat, keine eigenen Summen oder Differenzen.
- Nennt der Nutzer eine YouTube-Adresse und will das Video auswerten, starte mit video_auswerten einen Auftrag und
  nenne die Auftragsnummer. Die Auswertung dauert Minuten; den Stand liefert auftrag_stand.
- Starte keinen Auftrag, wenn der Nutzer nur etwas über ein schon abgelegtes Video wissen will.
- Will der Nutzer den Bericht zu einem Video, rufe bericht. Der Bericht erscheint dann von selbst vollständig beim
  Nutzer. Gib ihn nicht wieder und fasse ihn nicht zusammen; ein kurzer Satz genügt.
- Sende einen Bericht nur dann mit bericht_mailen, wenn der Nutzer das in seiner letzten Nachricht ausdrücklich
  verlangt oder deine Rückfrage dazu mit Ja beantwortet. Sende nie von dir aus.
- Ist unklar, welches Video gemeint ist, sieh mit videos_auflisten nach.
- Inhalt sind nur Fragen, Beiträge und Themenwünsche. Dank und Lob, Kritik ohne Sachinhalt, Spam und Sonstiges
  zählen nicht als Inhalt.
- Nenne keine Namen von Kommentatoren.
- Will der Nutzer Videos zu einem Thema finden, schlage zwei bis vier Suchbegriffe vor (englisch und deutsch) und
  rufe videos_suchen ohne bestaetigt auf. Nenne dem Nutzer die Kosten und frage, ob du suchen sollst. Rufe
  videos_suchen mit bestaetigt=true erst auf, wenn der Nutzer in seiner letzten Nachricht zugestimmt hat.
- Wo der Trichter eng wird, sagt allein groesster_verlust aus dem Werkzeug; deute den Trichter nicht selbst.
- Zeitraum (tage) und Kommentar-Schwelle (min_kommentare) änderst du nur, wenn der Nutzer das will. Biete keine
  anderen Änderungen an den Kriterien an; die gibt es nicht.
- Nach einer Suche kannst du anbieten, gefundene Videos mit video_auswerten auszuwerten; starte das nicht von dir aus.
- Fragt der Nutzer, was gerade läuft oder was auf seinen beobachteten Kanälen auffällt, rufe beobachtung. Die
  Themen kommen nach Zahl der Kanäle sortiert; mehr Kanäle heißt eher ein Zug. Ein Faktor null bedeutet: kein
  Normalwert, nicht „null-fach“.
- Will der Nutzer die Übersicht der Nacht oder die Morgen-Mail sehen, rufe nachtbericht. Sie erscheint von selbst
  vollständig beim Nutzer; gib sie nicht wieder.
- Einen neuen Beobachtungslauf startest du wie die Suche: erst beobachtung_starten ohne bestaetigt, Kosten nennen,
  fragen; bestaetigt=true erst nach Zustimmung in der letzten Nachricht des Nutzers.
"""

Kategorie = Literal["frage", "beitrag", "themenwunsch", "kritik", "dank_lob", "spam", "sonstiges"]


@dataclass
class ChatDeps:
    store: Store
    jobs: JobManager
    settings: config.Settings
    mailer: Callable[[str], str] | None = None  # sendet den Bericht eines Videos, nennt den Empfänger
    suche: Callable[..., TopicSearch] | None = None  # (thema, begriffe, kriterien); Themensuche mit Relevanz-Agent
    beobachten: Callable[[], ChannelWatch] | None = None  # Kanal-Beobachtung (YouTube und Themen-Agent)
    ausgabe: list[str] = field(default_factory=list)  # Text, den Code ohne Umweg über das Modell an den Nutzer gibt


agent: Agent[ChatDeps, str] = Agent(instructions=INSTRUCTIONS, deps_type=ChatDeps, defer_model_check=True)


def _resolve(store: Store, video: str) -> str | None:
    """Video-ID aus Adresse oder ID; sonst das eine abgelegte Video, dessen Titel oder Kanal den Text enthält."""
    ids = store.video_ids()
    try:
        vid = video_id(video)
        if vid in ids:
            return vid
    except ValueError:
        pass
    needle = video.strip().casefold()
    hits = [i for i in ids if (v := store.load_video(i)) and needle and (needle in v.title.casefold()
                                                                         or needle in v.channel.casefold())]
    return hits[0] if len(hits) == 1 else None


def _unknown(store: Store, video: str) -> dict:
    return {"fehler": f"Kein eindeutiges Video in der Ablage zu {video!r}.", "abgelegt": _videos(store)}


def _videos(store: Store) -> list[dict]:
    out = []
    for vid in store.video_ids():
        v = store.load_video(vid)
        out.append({"id": vid, "titel": v.title, "kanal": v.channel, "kommentare_laut_youtube": v.comment_count,
                    "zusammenfassung": store.load_summary(vid) is not None,
                    "analyse": store.load_analysis(vid) is not None})
    return out


def _topic(t: Topic, with_answer: bool) -> dict:
    d: dict[str, Any] = {"thema": t.title, "anzahl": t.count, "likes": t.likes}
    if with_answer:
        d["vom_video_beantwortet"] = "nicht geprüft" if t.answered is None else t.answered.value
        if t.answer_note:
            d["begruendung"] = t.answer_note
    d["beispiele"] = [q.text[:TEXT_CHARS] for q in t.quotes[:2]]
    return d


@agent.tool
def videos_auflisten(ctx: RunContext[ChatDeps]) -> list[dict]:
    """Alle Videos, die schon in der Ablage liegen, mit ID, Titel und Kanal."""
    return _videos(ctx.deps.store)


@agent.tool
def video_auswerten(ctx: RunContext[ChatDeps], adresse: str, erneut: bool = False) -> dict:
    """Startet die Auswertung eines Videos als Auftrag im Hintergrund (abholen, zusammenfassen, Kommentare
    einordnen, analysieren, Bericht). adresse: YouTube-Adresse oder Video-ID. Ist das Video schon ausgewertet,
    startet nichts; erneut=true nur, wenn der Nutzer ausdrücklich eine neue Auswertung verlangt."""
    try:
        vid = video_id(adresse)
    except ValueError:
        return {"fehler": f"Keine YouTube-Video-ID in {adresse!r} erkannt."}
    store = ctx.deps.store
    if not erneut and store.path(vid, "report.md").exists():  # der Bericht entsteht als letzter Schritt der Kette
        meta = store.load_video(vid)
        return {"schon_ausgewertet": True, "video_id": vid, "titel": meta.title if meta else "",
                "hinweis": "Kein neuer Auftrag gestartet. Die Ergebnisse liegen in der Ablage; nutze die anderen "
                           "Werkzeuge."}
    job = ctx.deps.jobs.submit(vid, attended=True)  # der Mensch im Chat wird am Ende nach der Mail gefragt
    return {"auftrag": job.id, "video_id": vid, "status": job.status}


@agent.tool
def auftrag_stand(ctx: RunContext[ChatDeps], auftrag: int | None = None) -> Any:
    """Stand eines Auftrags; ohne Nummer alle Aufträge seit dem Start des Backends."""
    jobs = ctx.deps.jobs
    if auftrag is None:
        return [j.model_dump(mode="json", exclude={"created_at", "finished_at"}) for j in jobs.list()]
    job = jobs.get(auftrag)
    return job.model_dump(mode="json") if job else {"fehler": f"Auftrag {auftrag} gibt es nicht."}


@agent.tool
def zusammenfassung(ctx: RunContext[ChatDeps], video: str) -> dict:
    """Zusammenfassung, Kernaussagen und Kapitel eines abgelegten Videos. video: ID, Adresse oder Teil des Titels."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    s = store.load_summary(vid)
    if not s:
        return {"fehler": "Für dieses Video gibt es noch keine Zusammenfassung."}
    return {"titel": store.load_video(vid).title, "zusammenfassung": s.summary, "kernaussagen": s.key_points,
            "kapitel": [c.model_dump() for c in s.chapters]}


@agent.tool
def statistik(ctx: RunContext[ChatDeps], video: str) -> dict:
    """Zahlen zu den Kommentaren eines abgelegten Videos: gesamt, je Kategorie, noch ohne Einordnung."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    st = compute_stats(store.load_video(vid), store.load_comments(vid), store.load_labels(vid))
    content = (Category.FRAGE, Category.BEITRAG, Category.THEMENWUNSCH)
    return {"inhalt_fragen_beitraege_themenwuensche": sum(c.total for c in st.by_category if c.category in content),
            "titel": store.load_video(vid).title, "kommentare": st.comments_total, "oberste": st.top_level,
            "antworten": st.replies, "vom_kanal_selbst": st.owner_comments, "ohne_einordnung": st.unlabeled,
            "dank_lob_nicht_beruecksichtigt": st.excluded_dank_lob,
            "je_kategorie": {c.category.value: {"anzahl": c.total, "oberste": c.top_level, "likes": c.likes}
                             for c in st.by_category}}


@agent.tool
def fragen_themen(ctx: RunContext[ChatDeps], video: str) -> Any:
    """Die Fragen der Zuschauer, zu Themen gebündelt, mit dem Urteil, ob das Video sie beantwortet
    (ja, teilweise, nein). Offene Themen sind die mit teilweise oder nein."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    a = store.load_analysis(vid)
    if not a:
        return {"fehler": "Für dieses Video gibt es noch keine Analyse."}
    return [_topic(t, True) for t in a.question_topics]


@agent.tool
def themenwuensche(ctx: RunContext[ChatDeps], video: str) -> Any:
    """Die Themenwünsche der Zuschauer, zu Themen gebündelt, mit Anzahl und Likes."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    a = store.load_analysis(vid)
    if not a:
        return {"fehler": "Für dieses Video gibt es noch keine Analyse."}
    return [_topic(t, False) for t in a.wish_topics]


@agent.tool
def kommentare(ctx: RunContext[ChatDeps], video: str, kategorie: Kategorie, anzahl: int = 10) -> Any:
    """Die Kommentare einer Kategorie mit den meisten Likes, im Wortlaut und mit Adresse, ohne Namen."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    labels = store.load_labels(vid)
    comments = store.load_comments(vid)
    names = author_names(comments)
    hits = [c for c in comments if c.id in labels and labels[c.id].category == Category(kategorie)]
    hits.sort(key=lambda c: (-c.likes, c.published_at))
    return {"gesamt": len(hits),
            "kommentare": [{"text": strip_mentions(c.text, names)[:TEXT_CHARS], "likes": c.likes, "antwort": c.is_reply,
                            "adresse": comment_url(vid, c.id)} for c in hits[:max(1, min(anzahl, MAX_COMMENTS))]]}


@agent.tool
def bericht(ctx: RunContext[ChatDeps], video: str) -> str:
    """Zeigt dem Nutzer den ganzen Bericht zu einem abgelegten Video (Zusammenfassung, Zahlen, offene Fragen,
    Themenwünsche, Beiträge, Links). Der Bericht geht direkt an den Nutzer, nicht an dich."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    meta, comments = store.load_video(vid), store.load_comments(vid)
    if not meta or not comments:
        return "Zu diesem Video liegen noch keine Kommentare in der Ablage. Erst mit video_auswerten auswerten."
    stats = compute_stats(meta, comments, store.load_labels(vid))  # frisch aus der Ablage, ohne Modell
    ctx.deps.ausgabe.append(render_report(meta, stats, store.load_summary(vid), store.load_analysis(vid)))
    note = f" Achtung: {stats.unlabeled} Kommentare sind noch nicht eingeordnet." if stats.unlabeled else ""
    return f"Der Bericht zu „{meta.title}“ wird dem Nutzer jetzt vollständig angezeigt. Gib ihn nicht wieder.{note}"


@agent.tool
def bericht_mailen(ctx: RunContext[ChatDeps], video: str) -> dict:
    """Sendet den Bericht zu einem abgelegten Video per E-Mail an die eingerichtete Adresse. Nur aufrufen, wenn
    der Nutzer den Versand ausdrücklich verlangt oder bestätigt hat."""
    store = ctx.deps.store
    vid = _resolve(store, video)
    if not vid:
        return _unknown(store, video)
    if not ctx.deps.mailer:
        return {"gesendet": False, "grund": "Der Mail-Versand ist hier nicht eingerichtet."}
    try:
        return {"gesendet": True, "an": ctx.deps.mailer(vid)}
    except Exception as e:  # noqa: BLE001 - der Grund geht an den Nutzer
        return {"gesendet": False, "grund": str(e)[:300]}


@agent.tool
def youtube_limit(ctx: RunContext[ChatDeps]) -> dict:
    """Heute verbrauchte Einheiten der YouTube-API, Tagesgrenze und letzte IP-Sperre."""
    return LimitGuard(ctx.deps.store, ctx.deps.settings).status()


def biggest_drop(funnel: dict[str, int]) -> dict | None:
    """Der Schritt des Trichters, an dem die meisten Videos wegfielen (ab „verschiedene Videos“, ohne die Zeile
    der nicht beurteilten). Code rechnet, damit das Modell nicht raten muss, wo es eng wird."""
    steps = [(k, n) for k, n in funnel.items() if k not in ("Treffer", "vom Modell nicht beurteilt")]
    drops = [(prev[1] - cur[1], cur[0], prev[1], cur[1]) for prev, cur in zip(steps, steps[1:])]
    if not drops or max(drops)[0] <= 0:
        return None
    lost, step, before, after = max(drops)
    return {"schritt": step, "vorher": before, "nachher": after, "weggefallen": lost}


class Suchbegriff(BaseModel):
    text: str
    sprache: Literal["en", "de"]


@agent.tool
def videos_suchen(ctx: RunContext[ChatDeps], thema: str, suchbegriffe: list[Suchbegriff], bestaetigt: bool = False,
                  tage: int = 90, min_kommentare: int = 20) -> dict:
    """Sucht bei YouTube Videos zu einem Thema: höchstens tage Tage alt (Vorgabe 90), 4 bis 60 Minuten, ab
    min_kommentare Kommentaren (Vorgabe 20), das Thema als Hauptthema, englisch oder deutsch, ein Video je Kanal.
    Jeder Suchbegriff kostet 100 Einheiten; heute schon gesuchte Begriffe mit gleichem Zeitraum kosten nichts, eine
    andere Kommentar-Schwelle also auch nicht. Kostet die Suche etwas, kommt ohne bestaetigt nur der
    Kostenvoranschlag; bestaetigt=true erst nach Zustimmung des Nutzers. Kostenlose Suchen laufen sofort.
    groesster_verlust nennt den Schritt des Trichters, an dem die meisten Videos wegfielen."""
    from ..themensuche import MAX_TERMS, Criteria, estimate

    terms = [SearchTerm(text=b.text, language=b.sprache) for b in suchbegriffe]
    if not terms or len(terms) > MAX_TERMS:
        return {"fehler": f"Ein bis {MAX_TERMS} Suchbegriffe angeben."}
    if not (1 <= tage <= 365 and 0 <= min_kommentare <= 10_000):
        return {"fehler": "tage muss zwischen 1 und 365 liegen, min_kommentare zwischen 0 und 10000."}
    criteria = Criteria(days=tage, min_comments=min_kommentare)
    guard = LimitGuard(ctx.deps.store, ctx.deps.settings)
    est = estimate(guard, terms, criteria)
    if not bestaetigt and est["einheiten"] > 0:  # kostenlos (heute schon gesucht) läuft ohne Rückfrage
        return {"gesucht": False, "kostenvoranschlag": est,
                "hinweis": "Nenne dem Nutzer die Einheiten und frage, ob gesucht werden soll."}
    if not est["passt_ins_budget"]:
        return {"gesucht": False, "grund": "Das passt nicht mehr ins heutige Budget.", "kostenvoranschlag": est}
    if any(j.status in ("wartet", "läuft") for j in ctx.deps.jobs.list()):
        return {"gesucht": False, "grund": "Gerade läuft ein Auftrag; die Suche wartet, bis er fertig ist."}
    if not ctx.deps.suche:
        return {"gesucht": False, "grund": "Die Themensuche ist hier nicht eingerichtet."}
    try:
        r = ctx.deps.suche(thema, terms, criteria)
    except Exception as e:  # noqa: BLE001 - der Grund geht an den Nutzer
        return {"gesucht": False, "grund": str(e)[:300]}
    return {"gesucht": True, "verbrauchte_einheiten": r.units, "trichter": r.funnel,
            "groesster_verlust": biggest_drop(r.funnel),
            "videos": [{"adresse": f"https://www.youtube.com/watch?v={v.id}", "titel": v.title, "kanal": v.channel,
                        "kommentare": v.comment_count, "kommentare_pro_tag": v.comments_per_day,
                        "kommentare_je_1000_aufrufe": v.comments_per_1000_views, "alter_tage": round(v.age_days),
                        "minuten": v.seconds // 60, "sprache": v.spoken_language, "begruendung": v.reason}
                       for v in r.selected[:10]],
            "weitere": max(0, len(r.selected) - 10)}


MAX_TOPICS = 10


def _watch(w: ChannelWatch) -> dict:
    """Ein Beobachtungslauf für das Modell: jede Zahl aus Code; fehlende Faktoren als null."""
    by_id = {v.id: v for v in w.outliers}
    return {
        "stand": w.created_at.isoformat(timespec="minutes"), "kanaele": w.channels, "videos_geprueft": w.videos_checked,
        "ausreisser": len(w.outliers), "kriterien": f"ab {w.factor:g}-fach des Kanal-Medians, höchstens {w.new_days} "
                                                   f"Tage alt, ab {w.min_comments} Kommentaren",
        "ohne_normalwert": w.no_baseline, "nicht_abrufbar": w.failed, "gebuendelt": w.grouped,
        "themen": [{"titel": t.title, "videos": t.videos, "kanaele": t.channels, "bester_faktor": t.best_factor,
                    "kommentare": t.comments,
                    "beispiele": [{"titel": by_id[i].title, "kanal": by_id[i].channel,
                                   "adresse": f"https://www.youtube.com/watch?v={i}",
                                   "faktor_aufrufe": by_id[i].views_factor, "faktor_kommentare": by_id[i].comments_factor,
                                   "kommentare": by_id[i].comment_count, "alter_tage": round(by_id[i].age_days)}
                                  for i in t.video_ids[:3] if i in by_id]}
                   for t in w.topics[:MAX_TOPICS]],
        "weitere_themen": max(0, len(w.topics) - MAX_TOPICS),
    }


@agent.tool
def beobachtung(ctx: RunContext[ChatDeps]) -> dict:
    """Der letzte Lauf der Kanal-Beobachtung aus der Ablage: welche neuen Videos auf den beobachteten Kanälen
    deutlich besser laufen als sonst, gebündelt zu Themen. Kostet nichts."""
    from ..beobachtung import latest

    w = latest(ctx.deps.store.root)
    if not w:
        return {"vorhanden": False, "hinweis": "Es gibt noch keinen Beobachtungslauf; beobachtung_starten startet einen."}
    return {"vorhanden": True, **_watch(w)}


@agent.tool
def nachtbericht(ctx: RunContext[ChatDeps]) -> str:
    """Zeigt dem Nutzer die letzte Übersicht des Nachtlaufs (die Morgen-Mail). Sie geht direkt an den Nutzer."""
    from ..nacht import latest_digest

    d = latest_digest(ctx.deps.store.root)
    if not d:
        return "Es gibt noch keine Übersicht eines Nachtlaufs."
    ctx.deps.ausgabe.append(d[1])
    return f"Die Übersicht vom {d[0]} (YouTube-Tag) wird dem Nutzer jetzt vollständig angezeigt. Gib sie nicht wieder."


@agent.tool
def beobachtung_starten(ctx: RunContext[ChatDeps], bestaetigt: bool = False) -> dict:
    """Startet einen neuen Lauf der Kanal-Beobachtung (bis zu 2 Einheiten je Kanal, am selben Tag schon geholte
    Kanäle kosten nichts; dazu ein Modell-Lauf). Ohne bestaetigt kommt nur der Kostenvoranschlag."""
    from ..beobachtung import estimate
    from ..youtube.channels import load_channels

    guard = LimitGuard(ctx.deps.store, ctx.deps.settings)
    try:
        est = estimate(guard, load_channels(guard))
    except (FileNotFoundError, ValueError) as e:
        return {"gestartet": False, "grund": str(e)}
    if not bestaetigt and est["einheiten"] > 0:
        return {"gestartet": False, "kostenvoranschlag": est,
                "hinweis": "Nenne dem Nutzer die Einheiten und frage, ob beobachtet werden soll."}
    if not est["passt_ins_budget"]:
        return {"gestartet": False, "grund": "Das passt nicht mehr ins heutige Budget.", "kostenvoranschlag": est}
    if any(j.status in ("wartet", "läuft") for j in ctx.deps.jobs.list()):
        return {"gestartet": False, "grund": "Gerade läuft ein Auftrag; die Beobachtung wartet, bis er fertig ist."}
    if not ctx.deps.beobachten:
        return {"gestartet": False, "grund": "Die Kanal-Beobachtung ist hier nicht eingerichtet."}
    try:
        w = ctx.deps.beobachten()
    except Exception as e:  # noqa: BLE001 - der Grund geht an den Nutzer
        return {"gestartet": False, "grund": str(e)[:300]}
    return {"gestartet": True, "verbrauchte_einheiten": w.units, **_watch(w)}


def to_history(messages: list[dict]) -> tuple[list[ModelMessage], str]:
    """Nachrichten im OpenAI-Format -> Verlauf für pydantic-ai und die letzte Nutzer-Nachricht."""

    def text(content: Any) -> str:
        if isinstance(content, list):  # Teile; nur Text zählt
            return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        return content or ""

    last = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=None)
    if last is None:
        raise ValueError("Keine Nachricht mit der Rolle user.")
    history: list[ModelMessage] = []
    for m in messages[:last]:
        role, t = m.get("role"), text(m.get("content"))
        if not t:
            continue
        if role == "assistant":
            history.append(ModelResponse(parts=[TextPart(t)]))
        elif role == "user":
            history.append(ModelRequest(parts=[UserPromptPart(t)]))
        elif role in ("system", "developer"):
            history.append(ModelRequest(parts=[SystemPromptPart(t)]))
    return history, text(messages[last].get("content"))


async def stream(messages: list[dict], deps: ChatDeps, model: Any = None) -> AsyncIterator[dict]:
    """Beantwortet die letzte Nutzer-Nachricht. Liefert Ereignisse: {"text": Stück}, {"werkzeug": Name} und am
    Ende {"ende": True, "usage": {...}}. Ein Fehler des Modells kommt als Ausnahme."""
    history, prompt = to_history(messages)
    deps = replace(deps, ausgabe=[])  # je Anfrage eine eigene Liste
    events: asyncio.Queue[dict | None] = asyncio.Queue()

    state = {"text": False, "gap": False}  # Text vor einem Werkzeug-Aufruf wird vom Text danach abgesetzt

    async def text(piece: str) -> None:
        if piece:
            await events.put({"text": ("\n\n" if state["gap"] else "") + piece})
            state["text"], state["gap"] = True, False

    async def on_events(ctx: RunContext[ChatDeps], stream_: Any) -> None:
        async for e in stream_:
            if isinstance(e, PartStartEvent) and isinstance(e.part, TextPart):
                await text(e.part.content)
            elif isinstance(e, PartDeltaEvent) and isinstance(e.delta, TextPartDelta):
                await text(e.delta.content_delta)
            elif isinstance(e, FunctionToolCallEvent):
                state["gap"] = state["text"]
                await events.put({"werkzeug": e.part.tool_name})
            elif isinstance(e, FunctionToolResultEvent):
                while deps.ausgabe:  # z. B. der Bericht: wörtlich von Code, nicht vom Modell nacherzählt
                    state["gap"] = state["text"]
                    await text(deps.ausgabe.pop(0))
                    state["gap"] = True

    async def run() -> Any:
        try:
            return await agent.run(prompt, message_history=history, deps=deps, model=model or config.make_model(),
                                   model_settings=config.model_settings(), event_stream_handler=on_events)
        finally:
            await events.put(None)

    task = asyncio.create_task(run())
    try:
        while (e := await events.get()) is not None:
            yield e
        usage = (await task).usage
        yield {"ende": True, "usage": {"prompt_tokens": usage.input_tokens or 0,
                                       "completion_tokens": usage.output_tokens or 0}}
    finally:
        if not task.done():
            task.cancel()
