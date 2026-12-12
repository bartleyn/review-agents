"""One call surface for every model: Claude direct, or any model behind Vercel AI Gateway.

Both backends speak the Anthropic Messages API, so the agents never know which one they
are on. The model name picks the backend:

    claude-opus-5-5             -> api.anthropic.com   (ANTHROPIC_API_KEY)
    anthropic/claude-opus-5     -> Vercel AI Gateway   (AI_GATEWAY_API_KEY)
    openai/gpt-5, google/...    -> Vercel AI Gateway

Claude-only request features (adaptive thinking, effort, refusal fallbacks) are sent only
on the direct backend; gateway requests carry just the portable core of the API.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import anthropic

GATEWAY_URL = "https://ai-gateway.vercel.sh"
DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000


def via_gateway(model: str) -> bool:
    return "/" in model


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def add(self, usage) -> None:
        self.calls += 1
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0


@dataclass
class LLM:
    """Lazily builds one async client per backend and routes each call by model name."""

    _clients: dict[str, anthropic.AsyncAnthropic] = field(default_factory=dict)

    def _client(self, gateway: bool) -> anthropic.AsyncAnthropic:
        key = "gateway" if gateway else "anthropic"
        if key not in self._clients:
            if gateway:
                api_key = os.environ.get("AI_GATEWAY_API_KEY")
                if not api_key:
                    raise RuntimeError("model routes through Vercel AI Gateway but AI_GATEWAY_API_KEY is unset")
                self._clients[key] = anthropic.AsyncAnthropic(api_key=api_key, base_url=GATEWAY_URL)
            else:
                # Zero-arg client: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
                self._clients[key] = anthropic.AsyncAnthropic()
        return self._clients[key]

    async def create(self, model: str, *, system: str, messages: list, tools: list, effort: str):
        common = dict(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},  # agent loops resend history every turn
        )
        if via_gateway(model):
            return await self._client(gateway=True).messages.create(**common)
        return await self._client(gateway=False).beta.messages.create(
            **common,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # a refused request is retried on a fallback model server-side
        )
