import json
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from forgeai.schemas import AgentDefinition, RetrievalConfig
from forgeai.ui.api_client import APIError, ForgeAIAPI, discover_agents


def _client(handler):
    api = ForgeAIAPI("http://forgeai.test")
    api.client.close()
    api.client = httpx.Client(
        base_url="http://forgeai.test",
        transport=httpx.MockTransport(handler),
    )
    return api


def _agent():
    return AgentDefinition(
        name="Policy assistant",
        system_prompt="Answer from policy evidence.",
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract={"answer": "string"},
        must_answer=["leave"],
        must_refuse=[],
        collection_name="collection",
        chroma_path="runs/api/run-1/artifacts/chroma",
        documents_dir="runs/api/run-1/documents",
    )


def test_ui_api_client_posts_factory_multipart_and_answers():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/factory/runs":
            body = request.read().decode("latin-1")
            assert 'name="brief"' in body
            assert "Answer policy questions" in body
            assert 'filename="policy.txt"' in body
            assert "policy contents" in body
            return httpx.Response(201, json={"id": "run-1", "status": "awaiting_answers"})
        return httpx.Response(200, json={"id": "run-1", "status": "completed"})

    api = _client(handler)
    try:
        started = api.start_factory(
            "Answer policy questions",
            [("policy.txt", b"policy contents")],
        )
        completed = api.submit_answers("run-1", {"Who is the audience?": "Shore staff"})
    finally:
        api.close()

    assert started["status"] == "awaiting_answers"
    assert completed["status"] == "completed"
    assert requests[0].method == "POST"
    assert requests[1].url.path == "/factory/runs/run-1/answers"
    assert json.loads(requests[1].read()) == {
        "answers": {"Who is the audience?": "Shore staff"}
    }


def test_ui_api_client_handles_connection_and_http_errors():
    def failing_handler(request):
        return httpx.Response(
            422,
            json={"detail": "Question answer does not match an intake question."},
        )

    api = _client(failing_handler)
    try:
        try:
            api.get_run("missing")
        except APIError as exc:
            assert "HTTP 422" in str(exc)
            assert "does not match" in str(exc)
        else:
            raise AssertionError("Expected APIError for an HTTP error response")
    finally:
        api.close()


def test_agent_discovery_loads_valid_generated_definitions_and_skips_invalid(tmp_path):
    artifact_dir = tmp_path / "run-1" / "artifacts"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "agent.json").write_text(
        _agent().model_dump_json(),
        encoding="utf-8",
    )
    invalid_dir = tmp_path / "run-2" / "artifacts"
    invalid_dir.mkdir(parents=True)
    (invalid_dir / "agent.json").write_text("{invalid json", encoding="utf-8")

    choices = discover_agents(tmp_path)

    assert len(choices) == 1
    assert choices[0][0] == "Policy assistant — run-1"
    assert choices[0][1]["collection_name"] == "collection"


def test_ui_api_client_chat_sends_selected_definition_and_message():
    def handler(request):
        assert request.url.path == "/chat"
        payload = json.loads(request.read())
        assert payload["agent"]["name"] == "Policy assistant"
        assert payload["message"] == "How much leave?"
        return httpx.Response(
            200,
            json={
                "reply": {
                    "answer": "Annual leave is 24 days.",
                    "citations": [],
                    "refused": False,
                    "refusal_reason": None,
                },
                "retrieved": [],
                "tool_results": [],
            },
        )

    api = _client(handler)
    try:
        result = api.chat(_agent().model_dump(mode="json"), "How much leave?")
    finally:
        api.close()

    assert result["reply"]["answer"] == "Annual leave is 24 days."


def test_streamlit_pages_render_and_navigation_works(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGEAI_API_DATA_DIR", str(tmp_path / "empty-agents"))
    monkeypatch.setattr(ForgeAIAPI, "health", lambda self: {"status": "ok"})
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    assert not app.exception
    assert any(item.value == "Agent Factory" for item in app.title)
    assert len(app.text_area) == 1
    assert len(app.get("file_uploader")) == 1

    app.radio[0].set_value("Agent Chat").run()

    assert not app.exception
    assert any("No valid generated agent definitions" in item.value for item in app.info)


def test_default_agent_root_uses_configured_trusted_root(monkeypatch, tmp_path):
    from forgeai.ui.chat_page import default_agent_root

    monkeypatch.setenv("FORGEAI_AGENT_ROOTS", str(tmp_path / "demos"))

    assert default_agent_root() == tmp_path / "demos"
