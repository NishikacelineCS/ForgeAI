"""Tests for schemas, JSON parsing, and the Groq client. No network."""

import json

import pytest

from forgeai.config import get_settings
from forgeai.errors import GroqAPIError, MalformedLLMResponse, MissingAPIKeyError
from forgeai.llm.groq_client import GroqClient
from forgeai.llm.parsing import parse_llm_json
from forgeai.schemas import RequirementsDocument, RetrievalConfig


def test_parse_raw_and_fenced_json():
    assert parse_llm_json('{"a": 1}') == {"a": 1}
    assert parse_llm_json('```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_llm_json('note\n[1, 2]\nthanks') == [1, 2]


def test_parse_rejects_empty_and_prose():
    with pytest.raises(MalformedLLMResponse):
        parse_llm_json("   ")
    with pytest.raises(MalformedLLMResponse):
        parse_llm_json("I cannot answer that as JSON.")


def test_retrieval_bounds_are_clamped():
    config = RetrievalConfig(chunk_size=10, chunk_overlap=999, top_k=0)
    assert config.chunk_size == 200
    assert config.chunk_overlap == 400
    assert config.top_k == 1


def test_requirements_reject_more_than_five_questions():
    payload = {
        "brief": "b",
        "scope": "s",
        "audience": "a",
        "tone": "t",
        "must_answer_topics": ["leave"],
        "must_refuse_topics": [],
        "document_inventory": [],
        "clarifying_qa": [{"question": f"q{i}", "answer": "a"} for i in range(6)],
    }
    with pytest.raises(ValueError):
        RequirementsDocument.model_validate(payload)


def test_settings_require_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        get_settings(require_api_key=True)


def test_settings_read_model_names(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "model-a")
    monkeypatch.setenv("GROQ_JUDGE_MODEL", "model-b")
    settings = get_settings()
    assert settings.groq_model == "model-a"
    assert settings.groq_judge_model == "model-b"
    assert settings.groq_api_key == "test-key"


def test_settings_default_model_is_used_by_groq_client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_JUDGE_MODEL", raising=False)

    settings = get_settings()
    client = GroqClient(settings, transport=lambda messages, model, json_mode: model)

    assert settings.groq_model == "openai/gpt-oss-20b"
    assert client.complete_text(system="system", user="user") == "openai/gpt-oss-20b"


def test_client_retries_malformed_json_then_succeeds():
    calls = {"n": 0}

    def transport(messages, model, json_mode):
        calls["n"] += 1
        if calls["n"] == 1:
            return "not json"
        return json.dumps({"ok": True})

    client = GroqClient(transport=transport, require_api_key=False)
    assert client.complete_json(system="s", user="u") == {"ok": True}
    assert calls["n"] == 2


def test_client_raises_after_repeated_malformed_json():
    client = GroqClient(transport=lambda *args: "nope", require_api_key=False)
    with pytest.raises(MalformedLLMResponse):
        client.complete_json(system="s", user="u")


def test_client_retries_api_errors():
    calls = {"n": 0}

    def transport(messages, model, json_mode):
        calls["n"] += 1
        if calls["n"] < 3:
            raise GroqAPIError("temporary")
        return "ok"

    client = GroqClient(transport=transport, require_api_key=False)
    assert client.complete_text(system="s", user="u") == "ok"
    assert calls["n"] == 3


def test_client_missing_key_without_transport(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        GroqClient()
