"""Thin Groq wrapper. The API key and model names come from the environment."""

from __future__ import annotations

import time
from typing import Callable

from forgeai.config import Settings, get_settings
from forgeai.errors import GroqAPIError, MalformedLLMResponse, MissingAPIKeyError
from forgeai.llm.parsing import parse_llm_json

Transport = Callable[[list[dict[str, str]], str, bool], str]


class GroqClient:
    """Chat client with retries for API errors and malformed JSON.

    Pass a transport callable in tests so the suite never needs a network call.
    A transport receives (messages, model, json_mode) and returns the text reply.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        transport: Transport | None = None,
        require_api_key: bool = True,
    ) -> None:
        self.settings = settings or get_settings(require_api_key=require_api_key and transport is None)
        self.model = model or self.settings.groq_model
        self._transport = transport
        self._sdk = None
        if transport is None:
            if not self.settings.groq_api_key:
                raise MissingAPIKeyError(
                    "Set GROQ_API_KEY in the environment or in a .env file. See .env.example."
                )
            self._sdk = _build_sdk(self.settings.groq_api_key)

    def complete_text(self, *, system: str, user: str, model: str | None = None) -> str:
        return self._call(system=system, user=user, model=model or self.model, json_mode=False)

    def complete_json(self, *, system: str, user: str, model: str | None = None) -> dict | list:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_llm_retries):
            try:
                text = self._call(
                    system=system,
                    user=user,
                    model=model or self.model,
                    json_mode=True,
                )
                return parse_llm_json(text)
            except MalformedLLMResponse as exc:
                last_error = exc
                self._pause(0.2 * (attempt + 1))
            except GroqAPIError:
                raise
        raise MalformedLLMResponse(
            f"The model did not return valid JSON after {self.settings.max_llm_retries} attempts. {last_error}"
        )

    def _call(self, *, system: str, user: str, model: str, json_mode: bool) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_error: Exception | None = None
        for attempt in range(self.settings.max_llm_retries):
            try:
                if self._transport is not None:
                    return self._transport(messages, model, json_mode)
                return self._call_sdk(messages, model, json_mode)
            except GroqAPIError as exc:
                last_error = exc
                self._pause(0.5 * (attempt + 1))
        raise GroqAPIError(
            f"Groq request failed after {self.settings.max_llm_retries} attempts. {last_error}"
        )

    def _call_sdk(self, messages: list[dict[str, str]], model: str, json_mode: bool) -> str:
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": 0,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            completion = self._sdk.chat.completions.create(**kwargs)
        except Exception as exc:  # SDK raises several types; one retry path handles them.
            raise GroqAPIError(f"Groq API error: {exc}") from exc
        try:
            content = completion.choices[0].message.content
        except (AttributeError, IndexError) as exc:
            raise GroqAPIError(f"Groq returned an unexpected payload: {exc}") from exc
        if not content:
            raise GroqAPIError("Groq returned an empty message.")
        return content

    def _pause(self, seconds: float) -> None:
        # Injected transports are used by tests. Do not slow them down.
        if self._transport is None:
            time.sleep(min(seconds, 2.0))


def _build_sdk(api_key: str):
    try:
        from groq import Groq
    except ImportError as exc:
        raise GroqAPIError("The groq package is not installed. Run: pip install -r requirements.txt") from exc
    return Groq(api_key=api_key)
