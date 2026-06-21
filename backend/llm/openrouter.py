"""OpenRouter client wrapper.

OpenRouter exposes an OpenAI-compatible API, so we use the official ``openai``
SDK pointed at OpenRouter's base URL. The key design goal for this project is
**per-call model selection** — different graph nodes (classify, grade, generate)
route to different models — so ``complete()`` always takes an explicit model and
records which model actually served the request for later cost tracking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from backend.config import Settings, get_settings

Message = dict[str, str]


@dataclass
class LLMResponse:
    """A single completion plus the metadata needed for cost/usage tracking."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class OpenRouterClient:
    """Per-call-model-selectable chat client over OpenRouter."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        # OpenRouter recommends these attribution headers for ranking/analytics.
        default_headers = {}
        if self.settings.openrouter_app_url:
            default_headers["HTTP-Referer"] = self.settings.openrouter_app_url
        if self.settings.openrouter_app_name:
            default_headers["X-Title"] = self.settings.openrouter_app_name

        self._client = OpenAI(
            base_url=self.settings.openrouter_base_url,
            api_key=self.settings.openrouter_api_key,
            default_headers=default_headers or None,
        )

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Run one chat completion against the given model."""
        resp = self._client.chat.completions.create(
            model=model,
            messages=list(messages),  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            content=choice.message.content or "",
            model=resp.model or model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
            raw=resp.model_dump(),
        )
