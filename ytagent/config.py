"""Einstellungen und Modell-Anbindung: Endpunkte, TokenPacer und make_model."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    """Wert aus der Umgebung; eine leere Zeile in der .env zählt wie nicht gesetzt."""
    return os.environ.get(name) or default


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def _on(name: str, default: bool) -> bool:
    value = (os.environ.get(name) or "").strip().lower()
    return default if not value else value not in ("0", "false", "no", "nein", "off", "aus")


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("YTAGENT_DATA_DIR") or ROOT / "data"))
    youtube_api_key: str = field(default_factory=lambda: _env("YOUTUBE_API_KEY", ""))
    # Tageskontingent der Data API und die Schwelle, ab der der Agent anhält und fragt
    quota_per_day: int = field(default_factory=lambda: _int("YOUTUBE_QUOTA_PER_DAY", 10_000))
    quota_stop_share: float = field(default_factory=lambda: _float("YOUTUBE_QUOTA_STOP_SHARE", 0.8))
    # Mindestabstand zwischen zwei Abrufen an dieselbe Stelle, in Sekunden (von, bis; Zufall dazwischen)
    api_gap: tuple[float, float] = (0.3, 0.6)
    transcript_gap: tuple[float, float] = (5.0, 10.0)
    backoff_minutes: tuple[int, ...] = (1, 5, 15)  # Pausen nach 429, bevor die Neuverbindung dran ist
    transcript_languages: tuple[str, ...] = ("de", "en")
    # DSL-Neuverbindung über die FRITZ!Box
    reconnect_mode: str = field(default_factory=lambda: _env("RECONNECT", "ask"))  # off | ask | auto
    reconnect_max_per_day: int = 3
    reconnect_min_gap_minutes: int = 30
    reconnect_wait_seconds: int = 90
    fritz_host: str = field(default_factory=lambda: _env("FRITZ_HOST", "fritz.box"))
    fritz_user: str = field(default_factory=lambda: _env("FRITZ_USER", ""))
    fritz_password: str = field(default_factory=lambda: _env("FRITZ_PASSWORD", ""))
    # Bericht per E-Mail (SMTP mit STARTTLS). Ohne MAIL_TO, MAIL_USER und MAIL_PASSWORD wird nie gesendet.
    mail_to: str = field(default_factory=lambda: _env("MAIL_TO", ""))
    mail_user: str = field(default_factory=lambda: _env("MAIL_USER", ""))
    mail_password: str = field(default_factory=lambda: _env("MAIL_PASSWORD", ""))
    mail_from_name: str = field(default_factory=lambda: _env("MAIL_FROM_NAME", ""))
    mail_host: str = field(default_factory=lambda: _env("MAIL_HOST", "smtp.gmail.com"))
    mail_port: int = field(default_factory=lambda: _int("MAIL_PORT", 587))
    # Läufe ohne Mensch (Auftrag über die Schnittstelle, Lauf ohne Terminal) senden von selbst; MAIL_AUTO=0 schaltet ab
    mail_auto: bool = field(default_factory=lambda: _on("MAIL_AUTO", True))
    # Backend: Mit YTAGENT_API_KEY verlangt jede Anfrage "Authorization: Bearer <Schlüssel>" (außer /health)
    api_key: str = field(default_factory=lambda: _env("YTAGENT_API_KEY"))
    # Modell
    endpoint: str = field(default_factory=lambda: _env("YTAGENT_ENDPOINT", "splash"))
    max_output_tokens: int = 16_384


ENDPOINTS: dict[str, dict[str, Any]] = {
    "omlx": {
        "url": _env("LLM_URL", "http://127.0.0.1:11434"),
        "model": _env("LLM_MODEL", "Qwen4-35B-A3B-oQ4e-mtp"),
        "key": _env("LLM_API_KEY", ""),
        "extra": {"chat_template_kwargs": {"enable_thinking": False}, "thinking_budget": 0},
    },
    "splash": {
        "url": _env("SPLASH_URL", "http://127.0.0.1:8000"),
        "model": _env("SPLASH_MODEL", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"),
        "key": _env("SPLASH_API_KEY", ""),
        # Denken auf low: in der Studie 12/12 mit 43 % weniger Tokens. SPLASH_REASONING=none|low|medium|high.
        "extra": {"reasoning_effort": _env("SPLASH_REASONING", "low")},
    },
    # Claude Haiku über Azure Foundry (Anthropic-Bereitstellung). Schlüssel aus AZURE_ANTHROPIC_KEY oder zur Laufzeit
    # per az, wenn AZURE_RESOURCE_GROUP und AZURE_AI_ACCOUNT gesetzt sind. Kostet Geld pro Token.
    "azure-haiku": {
        "vendor": "anthropic",
        "url": _env("AZURE_ANTHROPIC_URL", ""),
        "model": _env("AZURE_ANTHROPIC_MODEL", "claude-haiku-5-5"),
        "key": _env("AZURE_ANTHROPIC_KEY", ""),
        "key_cmd": ["az", "cognitiveservices", "account", "keys", "list", "-g", os.environ["AZURE_RESOURCE_GROUP"],
                    "-n", os.environ["AZURE_AI_ACCOUNT"], "--query", "key1", "-o", "tsv"]
        if os.environ.get("AZURE_RESOURCE_GROUP") and os.environ.get("AZURE_AI_ACCOUNT") else None,
        "tokens_per_minute": 300_000,
        "extra": {},
    },
}


def endpoint_key(ep: dict[str, Any]) -> str:
    """Schlüssel aus der Umgebung, sonst einmal per Befehl (az) holen; er bleibt nur im Speicher."""
    if ep.get("vendor") == "anthropic" and not ep["url"]:
        raise SystemExit("AZURE_ANTHROPIC_URL fehlt (https://<konto>.services.ai.azure.com/anthropic).")
    if not ep["key"] and ep.get("key_cmd"):
        ep["key"] = subprocess.run(ep["key_cmd"], capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    return ep["key"] or "none"


class TokenPacer:
    """Hält die Tokens pro gleitender Minute unter einer Grenze, bevor eine Anfrage rausgeht (Azure)."""

    def __init__(self, per_minute: int):
        self.per_minute, self.window, self.last, self.waited = per_minute, deque(), 0, 0.0

    async def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            if sum(n for _, n in self.window) + self.last <= self.per_minute or not self.window:
                return
            pause = 60 - (now - self.window[0][0]) + 0.5
            self.waited += pause
            await asyncio.sleep(pause)

    def add(self, tokens: int) -> None:
        self.window.append((time.monotonic(), tokens))
        self.last = tokens


PACER = TokenPacer(200_000)


def make_model(endpoint: str | None = None) -> Any:
    """pydantic-ai-Modell für einen Endpunkt aus ENDPOINTS (Vorgabe: Settings.endpoint)."""
    ep = ENDPOINTS[endpoint or Settings().endpoint]
    if ep.get("vendor") == "anthropic":  # Azure Foundry: {url}/v1/messages mit x-api-key
        import anthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        class PacedAnthropicModel(AnthropicModel):
            async def request(self, messages: Any, model_settings: Any, model_request_parameters: Any) -> Any:
                await PACER.wait()
                response = await super().request(messages, model_settings, model_request_parameters)
                PACER.add((response.usage.input_tokens or 0) + (response.usage.output_tokens or 0))
                return response

        client = anthropic.AsyncAnthropic(api_key=endpoint_key(ep), base_url=ep["url"], max_retries=8, timeout=300)
        PACER.per_minute = ep.get("tokens_per_minute", 300_000) * 2 // 3
        return PacedAnthropicModel(ep["model"], provider=AnthropicProvider(anthropic_client=client))
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(ep["model"], provider=OpenAIProvider(base_url=f"{ep['url']}/v1", api_key=endpoint_key(ep)))


def model_settings(endpoint: str | None = None, temperature: float = 0.0) -> dict[str, Any]:
    """Einstellungen für Agent(model_settings=...): Ausgabegrenze und die Zusatzfelder des Endpunkts (Denken)."""
    s = Settings()
    ep = ENDPOINTS[endpoint or s.endpoint]
    return {"temperature": temperature, "max_tokens": s.max_output_tokens, "extra_body": ep["extra"]}
