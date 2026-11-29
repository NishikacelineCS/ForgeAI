"""Turn an imperfect model string into JSON. No network calls."""

from __future__ import annotations

import json
import re

from forgeai.errors import MalformedLLMResponse


def parse_llm_json(text: str) -> dict | list:
    """Parse a JSON object or array from a model reply.

    Accepts raw JSON or a fenced ```json block. Raises MalformedLLMResponse
    when neither form is present.
    """
    if text is None or not str(text).strip():
        raise MalformedLLMResponse("The model returned an empty response.")
    raw = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise MalformedLLMResponse("The model response was not valid JSON.")


def expect_object(data: dict | list, what: str) -> dict:
    """Generation steps need a JSON object. A bare list is a malformed reply."""
    if not isinstance(data, dict):
        raise MalformedLLMResponse(f"{what} must be a JSON object, not a list.")
    return data
