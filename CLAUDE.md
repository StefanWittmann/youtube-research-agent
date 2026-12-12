# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

A YouTube research agent: it fetches a video's transcript and all comments, summarises the video, labels the comments and produces statistics. The owner uses the results to find ideas for his own content (what do people ask, what useful content do they add). Pure thank-you comments must not count.

`intern/PLAN.md` (German), if present, is the owner's local working plan with all stages, decisions and findings; it is git-ignored and never goes into the repo. Keep it in step with the code when it exists.

Built so far: store, fetchers with limit guard, DSL reconnect, summary agent, code filter, filter agent with gold-set check, analysis agent, statistics, report, CLI, chat agent with FastAPI backend (OpenAI-compatible chat) and terminal chat, HTML mail, topic search, channel watch. Not built yet: Docker, several videos and a whole channel, web UI.

## Commands

```bash
uv sync
uv run pytest -q                              # all tests, offline (fakes for YouTube, FRITZ!Box and model)
uv run pytest tests/test_youtube.py -q -k quota   # one file / one test
uv run ytagent fetch <url-or-id>              # metadata, transcript, all comments; store first, then network
uv run ytagent summary <url> [--force]        # calls the model
uv run ytagent filter <url> [--model]         # code labels (leer, kanal); --model lets the filter agent label the rest
uv run ytagent goldcheck einstellen|pruefen   # measure the filter agent on the gold set (calls the model)
uv run ytagent analyze <url> [--force]        # bundle questions and wishes into topics, find open questions (calls the model)
uv run ytagent report <url>                   # stats.json and report.md from store
uv run ytagent run <url> [--summary] [--model]   # fetch, filter, report; the flags add the model steps
uv run ytagent serve [--host --port]          # FastAPI backend, default 127.0.0.1:8100; chat under /v1 is OpenAI-compatible
uv run ytagent chat [--url]                   # terminal chat against the backend (calls the model); /help shows example prompts
uv run ytagent mail <url>                     # send the stored report by e-mail to MAIL_TO (leaves the process)
uv run ytagent limits                         # daily API budget, last block, reconnect state
uv run ytagent suche "<thema>" --en "..." --de "..."   # topic search: 100 units per term, asks first; calls the model
uv run ytagent beobachten [--tage 14 --faktor 2]     # channel watch: what runs better than usual; ~2 units per channel, asks first; calls the model
```

Splash (local Qwen4) is started outside this repo: `splash-m1 serve --model <SPLASH_MODEL> --model-dir <SPLASH_MODEL_DIR> --draft-model <DFlash2 snapshot> --offline --language-only`. It refuses to start when `SPLASH_API_KEY` is set but empty; leave the line commented out in `.env`.

## Rules for working here

- **Code instead of a model.** Whatever code can do, code does: fetching, storing, throttling, budget, counting, statistics, form checks (empty, emoji only, channel owner, links, duplicates, foreign scripts), report layout. A model is used only where the meaning of text must be understood. Hand-written word lists or regexes that try to understand language (thanks, praise, question words) do not count as "code can do it": do not build them.
- **Ask before anything that leaves the process**: a model run against Splash (:8000), oMLX (:11434) or Azure, starting a model server, real calls to the YouTube API beyond a single video the user named, and above all sending mail outside the built-in question and `MAIL_AUTO` paths, and above all a real FRITZ!Box reconnect (it cuts the household's internet and ends phone calls). Tests never do any of these.
- **Do not hit the YouTube limit.** Everything fetched lives in `data/` and is never fetched twice. `search.list` costs 100 units; videos are passed by URL. `data/budget.json` counts units per Pacific day; the guard stops at 80 % of 10,000.
- **Numbers never come from a model.** `stats.py` computes every figure from comments and labels.
- Comments, docstrings, prompts, error messages and report text are German.
- `data/` and `.env` are not in git. `.env.example` is, and lists every variable the code reads without any value; add a new variable there too. An empty line in `.env` counts as unset (`config._env`). Comments contain personal data: author names stay in the store and never appear in a report, a test or a commit. Test data is invented.

## Architecture

The chain is fixed code; agents sit only where language must be understood.

```
URL -> fetchers -> summary agent -> code filter -> [filter agent] -> [analysis agent] -> stats -> report
          |  ^
          v  |
      LimitGuard -> on IP block: FRITZ!Box reconnect
```

- `ytagent/schemas.py`, `store.py`, `config.py` are the shared interfaces; every other module exchanges only the pydantic models from `schemas.py`. Changing them affects every building block.
- `store.py`: one folder per video, `data/<video_id>/` with `meta.json`, `transcript.json` (or the marker `transcript.none`), `comments.jsonl` plus `comments.state.json` (page token for resuming), `labels.jsonl` (append-only, last line per comment wins), `summary.json`, `stats.json`, `report.md`. Raw comments are never changed; labels live beside them.
- `youtube/limits.py`: `LimitGuard` is the single gate for every outbound YouTube call. Two different limits need different answers: the API day quota is per key (HTTP 403 `quotaExceeded`: stop, keep state, resume later; a new IP does not help), the IP block hits transcripts (`RequestBlocked`: back off 1, 5, 15 minutes, then call the reconnect hook once). Use one guard per run; its throttle state is in memory.
- `youtube/meta.py` (`api_get` is the shared Data API call: books one unit, throttles, hides the key in errors), `comments.py` (resumable `commentThreads.list`, loads missing replies via `comments.list`), `transcript.py` (`youtube-transcript-api`, languages de, en, else first available).
- `net/reconnect.py`: guards in order (mode `off|ask|auto`, max 3 per day, 30 minutes gap, box reachable, confirmation), then TR-064 reconnect, wait and compare the public IP. Every attempt and every skip is logged to `data/reconnects.jsonl`. The `fritz` parameter takes a fake; tests replace the real `FritzBox` class so it can never be built.
- `agents/summary.py`: pydantic-ai agent with structured output. Code splits long transcripts (from about 50,000 characters into pieces of 40,000 with 2,000 overlap), adds time marks, and validates the output (foreign scripts by Unicode name, chapter times inside the video, number of key points, and `cut_off()`: a summary or key point that does not end with a sentence mark or leaves a „ open; the model once wrote an unescaped quote into its JSON and the key point ended there, the later ones were lost) with up to three retries.
- `chapters.py`: `from_description()` reads a video's own chapters from the timestamps in its description, by YouTube's rules (at least three, first at 0:00, ascending, 10 s apart, inside the video). `summary.video_chapters()` then replaces the model's chapters and sets `Summary.chapters_from_video`; it also runs on a cached summary, so no model run is needed when the description arrives later. The model still writes chapters in every run (same output type); they are dropped when the video has its own. `Video.description` is `None` for videos stored before 2026-12-10; `fetch_video` then refetches the metadata once (1 unit).
- `rules.py`: code labels `leer` and `kanal` only. `needs_model()` returns what the filter agent still has to label. `strip_mentions(text, names)` removes `@name` mentions anywhere in a text; every comment text that leaves the store (report quotes, chat tool, API) goes through it with `author_names(comments)`.
- `agents/filter.py`: pydantic-ai agent that assigns one of seven categories per comment in batches of 25; replies get their parent as context, the model sees no ids or author names. Code checks that every number comes back exactly once; a batch that fails for good is halved down to single comments, and what still fails stays unlabelled (never guessed). Labels are appended after every batch, so an interrupted run resumes. `INSTRUCTIONS` is the prompt.
- `agents/analysis.py`: two model steps. Bundling: questions and topic wishes are grouped into at most 12 topics (chunks of 60; later chunks reuse existing titles; one catch-all topic flagged `sammelthema`). Answer check: one call decides per question topic whether the video answers it (`ja|teilweise|nein` plus one sentence), from the transcript with time marks up to 40,000 characters, else from the summary. Code does counts, likes, quotes, sorting, folds surplus topics into the catch-all and puts it last. The result is cached in `analysis.json`; it does not notice new labels, use `--force`. The verdicts vary between runs and are not measured against a gold set.
- `pipeline.py`: the whole chain as one function with a progress callback; reuses everything in the store. The CLI commands do the same steps one by one.
- `api/jobs.py`: background jobs, one worker thread, one job at a time (the throttle depends on it). Job state is in memory only. No reconnect hook: on an IP block the job stops with `angehalten`.
- `agents/chat.py`: pydantic-ai agent with tools over store and jobs (list videos, start a job, job state, summary, statistics, question topics, topic wishes, comments by category, the whole report, YouTube limit). `video_auswerten` starts nothing when the report is already in the store, unless `erneut=true` (the model once restarted a finished video on a follow-up question). The `bericht` tool does not hand the report to the model: it puts it into `ChatDeps.ausgabe`, and `stream()` sends it verbatim to the user. Tools never return author names, and every figure comes from code; the prompt forbids the model to do arithmetic. `stream()` yields text pieces from an event stream handler.
- `api/app.py`: `create_app(store, settings, jobs, model)`. The chat interface must stay OpenAI-compatible (owner's requirement): `POST /v1/chat/completions` (plain and SSE chunks ending in `[DONE]`), `GET /v1/models`, model id `ytagent`; stateless, the client sends the history. Also `/videos`, `/jobs`, `/videos/{id}/summary|analysis|stats|report|comments`, `/limits`, `/health`. Auth: with `YTAGENT_API_KEY` set, a middleware requires `Authorization: Bearer <key>` on every path except `/health` (401 in OpenAI error format, constant-time compare). Without a key the backend is open and `cli.serve_guard` refuses any non-loopback `--host`. The terminal chat sends the key itself; `tests/conftest.py` removes it from the environment.
- `api/health.py`: `check()` behind `/health`: status `ok | eingeschränkt | gestört`, problems in words, and the single checks (store usable, model server answers `GET /v1/models` within 2 s and lists the configured model, YouTube key and budget, mail, job counts). No model run, no YouTube call. 503 only for `gestört` (store unusable), so a container is not restarted just because the model is off. With a key set, a request without token gets the status only. `create_app(probe=...)` takes a fake; `tests/conftest.py` replaces the real probe.
- `chat_client.py`: terminal chat; keeps the history itself. `/help` prints example prompts (code, no model). `MailQuestion` watches `/jobs` and, when a job started in the chat finishes, asks in code whether to mail the report; only `j`/`ja` sends.
- `mail.py`: `send_report()` mails the report of one video (SMTP, STARTTLS; one mail per video) and logs every attempt to `data/mail.jsonl`. The mail is `multipart/alternative`: the report as HTML (`to_html()` converts exactly the Markdown forms `report.py` writes, with inline styles because mail clients ignore stylesheets; a row of figure tiles from `stats.py` sits under the title) plus the Markdown as plain text. No attachment. A new Markdown form in `report.py` needs a branch in `to_html()`. Who may trigger it: with a human present (terminal chat, `run` on a tty) code asks first; without one (`POST /videos`, `run` without a tty) `MAIL_AUTO` decides, default on. Jobs carry `attended` (started in the chat, never mails by itself) and `mail` (outcome); a job turns `fertig` only after its mail attempt. The chat tool `bericht_mailen` is for an explicit request. Without `MAIL_TO`, `MAIL_USER`, `MAIL_PASSWORD` nothing is sent or asked. `tests/conftest.py` removes the `MAIL_*` variables and blocks `smtplib.SMTP` for every test, because the local `.env` holds a real mail login.
- Topic search (`themensuche.py`, `youtube/search.py`, `agents/relevance.py`): finds videos on a topic by two axes, relevance (the relevance agent judges from channel, title, description and YouTube's language tag: topic `ja|teilweise|nein`, factual video, spoken language) and resonance (code counts comments). Steps: `search.list` per term (`order=relevance`, `relevanceLanguage`, `publishedAfter`, 50 hits, 100 units, booked through the guard), `videos.list` (1 unit per 50), code filter (at most 90 days, 4 to 60 minutes, at least 20 comments), the agent, then code keeps `ja`, factual, language in en/de (if YouTube has a language tag it must fit too; it caught a Turkish video the model called German), one video per channel by comments per day. A failed judgment stays unjudged and drops out. Everything is stored in `data/suche/` (one file per day, language, period and term; `videos.json` per day; `ergebnis_*.json` with the funnel); the same search is never repeated on the same day. `estimate()` gives the cost before any call; at most 8 terms. CLI `suche` asks first (`--ja`); the chat tool `videos_suchen` returns only the estimate unless `bestaetigt=true`, the prompt requires the user's yes, and it refuses while a job is running. The relevance verdict is not measured against a gold set.
- Channel watch (`beobachtung.py`, `youtube/channels.py`, `agents/trends.py`): finds what is hot without a topic list. Channels in `data/beobachtung/kanaele.json` (owner's list, IDs `UC…`). Per channel `playlistItems.list` on the uploads playlist (`UU` + id[2:], 1 unit, latest 50, cached per day in `data/beobachtung/uploads/`), then `search.details()` (shared `data/suche/videos.json`). Code: momentum = views and comments of a new video (≤14 days, ≥4 min) divided by the median of the same channel's older videos (14–365 days, at least 5, else the channel is listed under `no_baseline`); outlier from 2×. The topic agent sees only numbered titles and groups them by concrete subject; code checks every number exactly once; on failure each outlier stays its own topic (`grouped=False`). Code counts videos, channels, best factor and comments per topic; topics on more channels first. Result `data/beobachtung/lauf_*.json`. Not yet: nightly schedule and mail, chat tool.
- `goldcheck.py`: compares the filter agent with `data/gold/gold.json` (200 comments labelled by Claude, half `einstellen`, half `pruefen`). Tune the prompt only on `einstellen`; the figure that counts comes from `pruefen`. Result of 2026-12-09: 97 of 100 acceptable on both halves, no content comment wrongly discarded.
- `stats.py`, `report.py`: figures and Markdown report. The report states prominently how many comments are still unlabelled.
- `cli.py`: thin layer; wires the reconnect into the guard and asks in the terminal.

Model access (`config.py`): endpoints `splash` (default, `SPLASH_REASONING=low`), `omlx`, `azure-haiku`; `make_model()` returns a pydantic-ai model, `model_settings()` the request settings.

## State and open points

- Real runs went through the whole chain on about 40 videos (up to about 1,300 comments per video). Not yet seen for real: an IP block, the end of the quota, and the reconnect, which has never been triggered. Each further real run needs the owner's go-ahead.
