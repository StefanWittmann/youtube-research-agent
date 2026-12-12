# YouTube-Research-Agent

Holt zu einem YouTube-Video das Transkript und alle Kommentare, fasst das Video zusammen, ordnet die Kommentare
ein und liefert eine Statistik: Was fragen die Leute, und welche brauchbaren Inhalte liefern sie selbst? Reine
Danke-Kommentare zählen nicht mit. Gedacht als Themenquelle für eigene Inhalte.

Das Sprachmodell läuft lokal: Qwen4 35B-A3B (4 Bit) auf einem Mac, angesprochen über eine OpenAI-kompatible
Schnittstelle. Transkript und Kommentare verlassen den Rechner nur auf dem Weg von YouTube zu dir.

## Ablauf

![Ablauf: vom Video-Link über Abholen, Zusammenfassung, Filter, Analyse und Statistik zum Bericht und zur E-Mail](docs/ablauf.svg)

Blau sind die Schritte, in denen das Modell Sprache versteht; alles andere ist fester Code. Jeder Schritt legt sein
Ergebnis in die Ablage und überspringt, was dort schon liegt.

Am Ende steht ein Bericht pro Video (Markdown, auf Wunsch als HTML-Mail):

- Zusammenfassung mit Kernaussagen und Kapiteln (hat das Video eigene Kapitel in der Beschreibung, gelten diese)
- Zahlen je Kategorie: Fragen, Beiträge, Themenwünsche, Kritik, Dank und Lob, Sonstiges, Spam
- **offene Fragen:** Fragen der Zuschauer, gebündelt zu Themen, mit dem Urteil, ob das Video sie beantwortet
- Themenwünsche und brauchbare Beiträge, jeweils mit Zitat und Link zum Kommentar

## Grundsätze

- **Code statt Modell.** Abholen, Ablage, Drosselung, Budget, Zählen, Statistik, Formprüfungen (leer, nur Emojis,
  Kommentar des Kanals) und der Aufbau des Berichts sind gewöhnlicher Code. Ein Modell kommt nur dort zum Einsatz,
  wo die Bedeutung eines Textes verstanden werden muss: Zusammenfassen, Einordnen, Fragen bündeln. Handgeschriebene
  Wortlisten für „Danke“ oder Fragewörter gibt es bewusst nicht.
- **Zahlen kommen nie aus dem Modell.** `stats.py` rechnet jede Zahl aus Kommentaren und Einordnungen.
- **Agenten mit fester Ausgabeform.** Jeder Agent ist ein pydantic-ai-Agent mit pydantic-Modell als Ausgabe. Code
  prüft die Antwort (jeder Kommentar genau einmal eingeordnet, Kapitelzeiten im Video, keine abgeschnittenen Sätze,
  keine fremden Schriftzeichen) und lässt bei Fehlern neu schreiben. Was nach mehreren Versuchen scheitert, bleibt
  uneingeordnet und wird im Bericht ausgewiesen, nie geraten.
- **Messen statt glauben.** Der Filter-Agent ist an einem Prüfsatz von 200 Kommentaren gemessen: auf der Hälfte, an
  der der Prompt nicht eingestellt wurde, 97 von 100 vertretbar eingeordnet, kein Kommentar mit Inhalt fälschlich als
  Dank aussortiert. Der Prüfsatz liegt nicht im Repo, weil er echte Kommentare enthält.
- **YouTube-Limit schonen.** Was einmal geholt ist, liegt in `data/` und wird nicht noch einmal geholt. Ein
  Budget-Buch zählt die API-Einheiten pro Tag und hält bei 80 % an.

## Zwei Limits

| Limit | hängt an | Antwort |
|---|---|---|
| Tageskontingent der YouTube Data API | API-Schlüssel | anhalten, Stand sichern, am nächsten Tag fortsetzen |
| IP-Sperre bei Transkripten | öffentliche IP | Pausen von 1, 5 und 15 Minuten, dann optional eine DSL-Neuverbindung über die FRITZ!Box (TR-064) |

Die Neuverbindung trennt das Internet des ganzen Haushalts. Sie ist daher abschaltbar (`RECONNECT=off|ask|auto`),
höchstens dreimal am Tag und mit 30 Minuten Abstand erlaubt, und jeder Versuch wird protokolliert.

## Voraussetzungen

- Python 3.11 oder neuer und [uv](https://docs.astral.sh/uv/)
- ein Schlüssel für die YouTube Data API v3 (Google-Cloud-Projekt)
- ein Modell-Server mit OpenAI-kompatibler Schnittstelle (`/v1/chat/completions`); getestet mit Qwen4 35B-A3B
  4 Bit auf einem Mac mit Apple Silicon. Die Adresse steht in `SPLASH_URL`, der Modellname in `SPLASH_MODEL`.
  Optional: Claude auf Azure Foundry als zweiter Endpunkt.

## Benutzen

```bash
uv sync
cp .env.example .env                                         # dann YOUTUBE_API_KEY und Modell eintragen
uv run ytagent run "https://www.youtube.com/watch?v=<id>"   # holen, per Code einordnen, Bericht schreiben
uv run ytagent run <id> --summary --model                    # dazu Zusammenfassung, Filter- und Analyse-Agent
uv run ytagent limits                                        # Tagesbudget und Neuverbindungen
uv run pytest -q                                             # alle Tests, ohne Netz und ohne Modell
```

Der Bericht liegt danach in `data/<video_id>/report.md`. Die einzelnen Schritte gibt es auch als eigene Befehle:
`fetch`, `summary`, `filter`, `analyze`, `report`, `mail`.

Einstellungen stehen in `.env`; die Vorlage mit allen Variablen und ihren Vorgaben ist `.env.example`.

### Backend und Chat

```bash
uv run ytagent serve     # FastAPI-Backend auf 127.0.0.1:8100
uv run ytagent chat      # Chat im Terminal gegen das Backend; /help zeigt Beispiele
```

Der Chat-Endpunkt ist OpenAI-kompatibel (`POST /v1/chat/completions`, auch als Strom; `GET /v1/models`, Modell
`ytagent`). Jedes Chat-Programm, das einen OpenAI-Endpunkt annimmt, kann also mit dem Agenten sprechen. Der
Gesprächs-Agent hat Werkzeuge über Ablage und Aufträge: Videos auflisten, Auswertung starten, Stand abfragen,
Zusammenfassung, Statistik, Fragen-Themen, Kommentare je Kategorie, Bericht. Auswertungen laufen als Aufträge im
Hintergrund, immer einer nach dem anderen.

Weitere Endpunkte: `/videos`, `/jobs`, `/videos/{id}/summary|analysis|stats|report|comments`, `/limits`, `/health`.

**Schlüssel:** Mit `YTAGENT_API_KEY` verlangt das Backend bei jeder Anfrage `Authorization: Bearer <Schlüssel>`
(außer `/health`). Ohne Schlüssel startet es nur auf `127.0.0.1`; `--host 0.0.0.0` ohne Schlüssel wird abgelehnt.

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"   # Schlüssel erzeugen
curl -H "Authorization: Bearer <Schlüssel>" http://127.0.0.1:8100/videos
```

**Zustand:** `GET /health` meldet `ok`, `eingeschränkt` oder `gestört`, nennt die Probleme in Worten und zeigt die
Einzelprüfungen (Ablage, Modell-Server, YouTube-Schlüssel und Budget, Mail, Aufträge). Die Prüfung kostet nichts:
kein Modell-Lauf, kein Aufruf bei YouTube.

### Docker

Im Container läuft nur das Backend. Das Modell bleibt auf dem Mac, weil Docker dort keine GPU weitergibt; der
Container erreicht den Modell-Server über `host.docker.internal`. Ablage und Budget-Buch liegen als Volume in
`data/`, es sind also dieselben Daten wie ohne Docker.

```bash
# in der .env: YTAGENT_API_KEY setzen (ohne Schlüssel startet das Backend im Container nicht)
docker compose up -d --build
curl http://127.0.0.1:8100/health      # Status; mit Token alle Einzelprüfungen
uv run ytagent chat                    # Chat auf dem Mac gegen den Container, schickt den Schlüssel mit
docker compose down
```

| Variable | Vorgabe | Zweck |
|---|---|---|
| `DOCKER_SPLASH_URL` | `http://host.docker.internal:8000` | Modell-Server aus Sicht des Containers |
| `DOCKER_LLM_URL` | `http://host.docker.internal:11434` | zweiter Modell-Server (oMLX) |
| `YTAGENT_DATA` | `./data` | Ordner der Ablage auf dem Mac |

Der Modell-Server muss Anfragen mit dem Namen `host.docker.internal` annehmen. Splash lehnt sie sonst mit 403 ab;
es braucht beim Start `--allowed-host host.docker.internal` (es lauscht weiter nur auf `127.0.0.1`).

Die `.env` kommt über `env_file` in den Container, nie ins Image. Der Port ist nur auf dem Mac erreichbar
(`127.0.0.1:8100`); für das Heimnetz in `docker-compose.yml` auf `8100:8100` ändern. Im Container ist die
DSL-Neuverbindung abgeschaltet: Bei einer IP-Sperre hält der Auftrag an. Aufträge über die Schnittstelle laufen
ohne Mensch und mailen den Bericht daher von selbst, solange `MAIL_AUTO` nicht `0` ist.

### Bericht per E-Mail

Mit `MAIL_TO`, `MAIL_USER` und `MAIL_PASSWORD` in der `.env` (SMTP mit STARTTLS) versendet der Agent den Bericht als
HTML-Mail, eine Mail je Video, mit reinem Text als Alternative. Ohne diese Angaben wird nie gesendet und nie
gefragt.

| Wo | Was am Ende passiert |
|---|---|
| Chat im Terminal | fragt nach jedem dort gestarteten Auftrag: „Bericht per E-Mail senden? [j/N]“ |
| `ytagent run` am Terminal | fragt ebenso; `--mail` sendet ohne Frage, `--no-mail` nie |
| ohne Mensch (`POST /videos`, `run` ohne Terminal) | sendet von selbst; `MAIL_AUTO=0` schaltet das ab |

## Datenschutz

Kommentare enthalten personenbezogene Daten. Namen der Kommentierenden bleiben in der lokalen Ablage und erscheinen
nie im Bericht, im Chat oder in der API; auch `@Namen` in Zitaten werden entfernt. Das Modell sieht beim Einordnen
weder Namen noch IDs. `data/` und `.env` stehen in `.gitignore`. Testdaten sind erfunden.

## Aufbau

```
ytagent/
  schemas.py, store.py, config.py   gemeinsame Schnittstellen: pydantic-Modelle, Ablage, Einstellungen
  youtube/                          Metadaten, Kommentare, Transkript, LimitGuard
  net/reconnect.py                  DSL-Neuverbindung über die FRITZ!Box
  agents/                           Zusammenfassung, Filter, Analyse, Gespräch (pydantic-ai)
  rules.py, chapters.py             Code-Filter, Kapitel aus der Beschreibung
  stats.py, report.py, mail.py      Zahlen, Markdown-Bericht, HTML-Mail
  pipeline.py, cli.py               ganze Kette, Befehlszeile
  api/                              FastAPI-Backend, Aufträge, Health
  chat_client.py                    Chat im Terminal
Dockerfile, docker-compose.yml      Backend im Container
tests/                              über 200 Tests, alle ohne Netz (Attrappen für YouTube, FRITZ!Box und Modell)
```

Code, Kommentare, Prompts und Berichte sind deutsch.

## Stand

Gebaut und an echten Videos gelaufen: Abholen, Zusammenfassung, Filter, Analyse, Statistik, Bericht, Mail,
Backend und Chat; das Backend läuft auch im Docker-Container. Ein Video mit knapp 1.300 Kommentaren braucht gut 20 Minuten und etwa 37 API-Einheiten.
Nicht echt erlebt: eine IP-Sperre, das Ende des Tageskontingents und die DSL-Neuverbindung (nur mit Attrappen
getestet).

Offen:

- Auswertung über mehrere Videos und einen ganzen Kanal
- Web-Oberfläche

## Lizenz

[MIT](LICENSE)
