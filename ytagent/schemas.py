"""Gemeinsame Datenformen. Jeder Baustein tauscht nur diese Modelle aus; die Ablage schreibt sie als JSON."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Video(BaseModel):
    """Metadaten eines Videos (aus videos.list)."""

    id: str
    title: str
    channel: str
    channel_id: str
    published_at: datetime
    duration: str = ""  # ISO 8601, z. B. PT12M26S
    language: str | None = None
    view_count: int = 0
    comment_count: int = 0  # Zahl laut API; sagt vor dem Abholen, was das Video kostet
    description: str | None = None  # None = noch nicht geholt (ältere Ablage); enthält oft die Kapitel des Videos
    fetched_at: datetime


class TranscriptSegment(BaseModel):
    start: float  # Sekunden
    text: str


class Transcript(BaseModel):
    video_id: str
    language: str
    generated: bool  # automatisch erzeugte Untertitel
    segments: list[TranscriptSegment]
    fetched_at: datetime

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)


class Comment(BaseModel):
    """Ein Kommentar oder eine Antwort. parent_id ist None bei obersten Kommentaren."""

    id: str
    video_id: str
    parent_id: str | None = None
    author: str = ""  # bleibt in der Ablage, erscheint nicht im Bericht
    author_channel_id: str | None = None
    is_owner: bool = False  # vom Kanal des Videos selbst
    text: str
    likes: int = 0
    reply_count: int = 0
    published_at: datetime

    @property
    def is_reply(self) -> bool:
        return self.parent_id is not None


class CommentState(BaseModel):
    """Fortschritt beim Abholen der Kommentare, damit ein abgebrochener Lauf fortsetzen kann."""

    video_id: str
    next_page_token: str | None = None
    pages: int = 0
    complete: bool = False
    disabled: bool = False  # Kommentare am Video abgeschaltet
    refreshed_at: datetime | None = None  # zuletzt nachgeladen (refresh_comments); None = nur einmal abgeholt


class Category(StrEnum):
    FRAGE = "frage"
    BEITRAG = "beitrag"  # Ergänzung, Korrektur, Erfahrung, Link
    THEMENWUNSCH = "themenwunsch"
    KRITIK = "kritik"
    DANK_LOB = "dank_lob"
    SPAM = "spam"
    SONSTIGES = "sonstiges"
    LEER = "leer"  # kein Text oder nur Emojis und Zeichen; vergibt Code
    KANAL = "kanal"  # Kommentar des Kanals selbst; vergibt Code


class LabelSource(StrEnum):
    CODE = "code"
    MODELL = "modell"


class Label(BaseModel):
    """Einordnung eines Kommentars. Rohdaten bleiben unverändert; Labels liegen in einer eigenen Datei."""

    comment_id: str
    category: Category
    source: LabelSource
    reason: str = ""  # bei Code der Name der Prüfung, beim Modell leer oder kurzer Grund


class Chapter(BaseModel):
    start: float  # Sekunden
    title: str


class Summary(BaseModel):
    video_id: str
    summary: str  # 5 bis 7 Sätze
    key_points: list[str] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)
    chapters_from_video: bool = False  # True = aus der Videobeschreibung übernommen, nicht vom Modell
    model: str = ""
    created_at: datetime


class CategoryCount(BaseModel):
    category: Category
    total: int
    top_level: int
    replies: int
    likes: int


class Quote(BaseModel):
    """Originalzitat für den Bericht, ohne Namen."""

    comment_id: str
    text: str
    likes: int
    url: str


class VideoStats(BaseModel):
    """Alle Zahlen kommen aus Kommentaren und Labels, nie aus einem Modell."""

    video_id: str
    comments_total: int
    top_level: int
    replies: int
    owner_comments: int
    unlabeled: int  # noch ohne Einordnung (Stufe 2 fehlt)
    excluded_dank_lob: int  # eigens ausgewiesen: nicht berücksichtigte Danke- und Lob-Kommentare
    by_category: list[CategoryCount]
    top_questions: list[Quote] = Field(default_factory=list)  # nach Likes
    top_contributions: list[Quote] = Field(default_factory=list)
    topic_wishes: list[Quote] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)  # in Kommentaren genannte Adressen
    created_at: datetime


class Answered(StrEnum):
    """Beantwortet das Video die Fragen eines Themas?"""

    JA = "ja"
    TEILWEISE = "teilweise"
    NEIN = "nein"


class Topic(BaseModel):
    """Ein Thema aus gebündelten Kommentaren. Titel und answered kommen vom Modell, alle Zahlen und Zitate von Code."""

    title: str
    comment_ids: list[str]
    count: int
    likes: int
    answered: Answered | None = None  # nur bei Fragen-Themen
    misc: bool = False  # Sammelthema für Einzelfälle; steht am Ende und wird nicht gegen das Video geprüft
    answer_note: str = ""  # ein Satz: wo das Video es beantwortet oder was fehlt
    quotes: list[Quote] = Field(default_factory=list)


class Analysis(BaseModel):
    video_id: str
    question_topics: list[Topic] = Field(default_factory=list)  # absteigend nach count, dann likes
    wish_topics: list[Topic] = Field(default_factory=list)
    model: str = ""
    created_at: datetime


class ReconnectResult(BaseModel):
    at: datetime
    old_ip: str | None
    new_ip: str | None
    changed: bool
    skipped: str = ""  # Grund, falls keine Neuverbindung ausgelöst wurde


# -- Themensuche -------------------------------------------------------------------------------------------------------


class Relevance(StrEnum):
    """Urteil des Relevanz-Agenten: Ist das Thema der Suche das Hauptthema des Videos?"""

    JA = "ja"
    TEILWEISE = "teilweise"  # ein Abschnitt in einem breiteren Video oder Kurs
    NEIN = "nein"


class SearchTerm(BaseModel):
    text: str
    language: str  # Sprachvorgabe der Suche (relevanceLanguage), z. B. en oder de


class FoundVideo(BaseModel):
    """Ein Video aus der Themensuche. Die Zahlen rechnet Code; relevance, factual, spoken_language und reason
    kommen vom Relevanz-Agenten (None = nicht beurteilt)."""

    id: str
    title: str
    channel: str
    channel_id: str
    published_at: datetime
    seconds: int = 0
    language: str | None = None  # Sprachangabe von YouTube, oft leer oder falsch
    view_count: int = 0
    comment_count: int = 0
    description: str = ""
    terms: list[str] = []  # Suchbegriffe, die das Video gefunden haben
    age_days: float = 0.0
    comments_per_day: float = 0.0
    comments_per_1000_views: float = 0.0
    relevance: Relevance | None = None
    factual: bool | None = None
    spoken_language: str | None = None
    reason: str = ""


class TopicSearch(BaseModel):
    """Ergebnis einer Themensuche: Kriterien, Trichter (Schritt -> Zahl), beurteilte und ausgewählte Videos."""

    topic: str
    terms: list[SearchTerm]
    languages: list[str]
    days: int
    min_seconds: int
    max_seconds: int
    min_comments: int
    units: int  # verbrauchte API-Einheiten dieser Suche
    funnel: dict[str, int]
    judged: list[FoundVideo]
    selected: list[FoundVideo]
    created_at: datetime


class WatchedVideo(BaseModel):
    """Ein neues Video eines beobachteten Kanals. Alle Zahlen rechnet Code; die Faktoren vergleichen mit dem
    üblichen Video desselben Kanals (Median der älteren Videos)."""

    id: str
    title: str
    channel: str
    channel_id: str
    published_at: datetime
    seconds: int = 0
    age_days: float = 0.0
    view_count: int = 0
    comment_count: int = 0
    views_factor: float | None = 0.0  # Aufrufe geteilt durch den Median des Kanals
    comments_factor: float | None = 0.0  # None: Median des Kanals ist 0, es gibt keinen Normalwert

    def best_factor(self) -> float:
        """Der höhere der beiden Faktoren; ein fehlender zählt nicht."""
        return max((f for f in (self.views_factor, self.comments_factor) if f is not None), default=0.0)


class TrendTopic(BaseModel):
    """Ein Thema aus den Ausreißern: Titel vom Themen-Agenten, alle Zahlen von Code."""

    title: str
    video_ids: list[str]
    videos: int
    channels: int  # verschiedene Kanäle: je mehr, desto eher ein Zug
    best_factor: float
    comments: int


class ChannelWatch(BaseModel):
    """Ergebnis eines Beobachtungslaufs."""

    channels: int
    units: int
    videos_checked: int
    new_days: int
    factor: float
    min_comments: int = 0
    no_baseline: list[str]  # Kanäle mit zu wenig älteren Videos für einen Normalwert
    failed: list[str]  # Kanäle, deren Uploads nicht abrufbar waren
    outliers: list[WatchedVideo]
    topics: list[TrendTopic]
    grouped: bool  # False: Themen-Agent ohne gültige Antwort, Ausreißer ungebündelt
    created_at: datetime
