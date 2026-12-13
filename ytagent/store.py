"""Ablage auf der Platte: data/<video_id>/. Was hier liegt, wird nicht noch einmal geholt.

    meta.json            Video
    transcript.json      Transcript
    transcript.none      Merker: kein Transkript vorhanden
    comments.jsonl       ein Comment pro Zeile, seitenweise angehängt
    comments.state.json  CommentState (pageToken der nächsten Seite)
    labels.jsonl         ein Label pro Zeile; spätere Zeilen ersetzen frühere zum selben Kommentar
    summary.json         Summary
    analysis.json        Analysis (Fragen und Themenwünsche zu Themen gebündelt)
    stats.json           VideoStats
    report.md            Bericht

Übergreifend: data/budget.json (API-Einheiten pro Tag), data/reconnects.jsonl (Protokoll der Neuverbindungen).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from .config import Settings
from .schemas import Analysis, Comment, CommentState, Label, Summary, Transcript, Video, VideoStats

M = TypeVar("M", bound=BaseModel)

_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def video_id(url_or_id: str) -> str:
    """Video-ID aus jeder üblichen YouTube-Adresse oder aus der nackten ID."""
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    m = _ID.search(s)
    if not m:
        raise ValueError(f"Keine YouTube-Video-ID erkannt: {url_or_id!r}")
    return m.group(1)


def comment_url(video: str, comment: str) -> str:
    return f"https://www.youtube.com/watch?v={video}&lc={comment}"


class Store:
    def __init__(self, data_dir: Path | None = None):
        self.root = Path(data_dir or Settings().data_dir)

    def dir(self, vid: str) -> Path:
        d = self.root / vid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, vid: str, name: str) -> Path:
        return self.dir(vid) / name

    # -- einzelne Modelle ------------------------------------------------------------------------------------------
    def _load(self, vid: str, name: str, model: type[M]) -> M | None:
        p = self.path(vid, name)
        return model.model_validate_json(p.read_text(encoding="utf-8")) if p.exists() else None

    def _save(self, vid: str, name: str, obj: BaseModel) -> None:
        p = self.path(vid, name)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(obj.model_dump_json(indent=1), encoding="utf-8")
        tmp.replace(p)  # nie eine halb geschriebene Datei hinterlassen

    def video_ids(self) -> list[str]:
        """Alle Videos der Ablage (Ordner mit meta.json), nach ID sortiert."""
        if not self.root.is_dir():
            return []
        return sorted(d.name for d in self.root.iterdir() if (d / "meta.json").is_file())

    def load_video(self, vid: str) -> Video | None:
        return self._load(vid, "meta.json", Video)

    def save_video(self, video: Video) -> None:
        self._save(video.id, "meta.json", video)

    def load_transcript(self, vid: str) -> Transcript | None:
        return self._load(vid, "transcript.json", Transcript)

    def save_transcript(self, t: Transcript) -> None:
        self._save(t.video_id, "transcript.json", t)

    def no_transcript(self, vid: str) -> bool:
        """Merker: Für dieses Video gibt es kein Transkript; nicht bei jedem Lauf neu anfragen."""
        return self.path(vid, "transcript.none").exists()

    def mark_no_transcript(self, vid: str) -> None:
        self.path(vid, "transcript.none").touch()

    def load_summary(self, vid: str) -> Summary | None:
        return self._load(vid, "summary.json", Summary)

    def save_summary(self, s: Summary) -> None:
        self._save(s.video_id, "summary.json", s)

    def load_analysis(self, vid: str) -> Analysis | None:
        """Die Analyse; Zitattexte kommen frisch und vollständig aus den Kommentaren. Ältere analysis.json haben
        auf 500 Zeichen gekürzte Zitate gespeichert, so braucht es dafür keinen neuen Modell-Lauf."""
        a = self._load(vid, "analysis.json", Analysis)
        if a is None:
            return None
        from .stats import full_quotes  # stats importiert die Ablage

        return full_quotes(a, self.load_comments(vid))

    def save_analysis(self, a: Analysis) -> None:
        self._save(a.video_id, "analysis.json", a)

    def load_stats(self, vid: str) -> VideoStats | None:
        return self._load(vid, "stats.json", VideoStats)

    def save_stats(self, s: VideoStats) -> None:
        self._save(s.video_id, "stats.json", s)

    def load_comment_state(self, vid: str) -> CommentState:
        return self._load(vid, "comments.state.json", CommentState) or CommentState(video_id=vid)

    def save_comment_state(self, s: CommentState) -> None:
        self._save(s.video_id, "comments.state.json", s)

    # -- Listen als JSONL ------------------------------------------------------------------------------------------
    def _lines(self, vid: str, name: str, model: type[M]) -> list[M]:
        p = self.path(vid, name)
        if not p.exists():
            return []
        return [model.model_validate_json(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _append(self, vid: str, name: str, items: list[BaseModel]) -> None:
        if not items:
            return
        with self.path(vid, name).open("a", encoding="utf-8") as f:
            for it in items:
                f.write(it.model_dump_json() + "\n")

    def load_comments(self, vid: str) -> list[Comment]:
        """Alle abgelegten Kommentare, ohne Dubletten (eine Seite kann nach einem Abbruch doppelt ankommen)."""
        seen: dict[str, Comment] = {}
        for c in self._lines(vid, "comments.jsonl", Comment):
            seen[c.id] = c
        return list(seen.values())

    def append_comments(self, vid: str, comments: list[Comment]) -> None:
        self._append(vid, "comments.jsonl", list(comments))

    def load_labels(self, vid: str) -> dict[str, Label]:
        """Label je Kommentar; die letzte Zeile zu einer ID gilt."""
        return {lb.comment_id: lb for lb in self._lines(vid, "labels.jsonl", Label)}

    def append_labels(self, vid: str, labels: list[Label]) -> None:
        self._append(vid, "labels.jsonl", list(labels))

    def save_report(self, vid: str, markdown: str) -> Path:
        p = self.path(vid, "report.md")
        p.write_text(markdown, encoding="utf-8")
        return p

    # -- übergreifend ----------------------------------------------------------------------------------------------
    def read_json(self, name: str, default: dict) -> dict:
        p = self.root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def write_json(self, name: str, data: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    def append_jsonl(self, name: str, obj: BaseModel) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / name).open("a", encoding="utf-8") as f:
            f.write(obj.model_dump_json() + "\n")
