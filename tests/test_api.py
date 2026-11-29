from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import forgeai.api as api
from forgeai.config import Settings
from forgeai.schemas import (
    AgentDefinition,
    FactoryRunResult,
    RequirementsDocument,
    RetrievedChunk,
    RetrievalConfig,
)


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGEAI_API_DATA_DIR", str(tmp_path / "api-data"))
    api.app.dependency_overrides.clear()
    with TestClient(api.app) as client:
        yield client
    api.app.dependency_overrides.clear()


class IntakeLLM:
    def __init__(self, questions=None):
        self.questions = (
            ["Who is the intended audience?"] if questions is None else questions
        )

    def complete_json(self, *, system, user, model=None):
        return {"questions": self.questions}


def _clients(generator=None):
    settings = Settings(
        groq_api_key="",
        groq_model="mock-generator",
        groq_judge_model="mock-judge",
        embedding_backend="hash",
        embedding_model="hash",
        chroma_root=Path("runs/chroma"),
    )
    return api.FactoryClients(
        settings=settings,
        generator=generator or IntakeLLM(),
        judge=IntakeLLM([]),
    )


def _override_clients(clients):
    api.app.dependency_overrides[api.get_factory_clients] = lambda: clients
    api.app.dependency_overrides[api.get_factory_clients_provider] = lambda: lambda: clients


def _factory_result():
    return FactoryRunResult(
        requirements=RequirementsDocument(
            brief="Answer policy questions.",
            scope="Policy",
            audience="Employees",
            tone="Clear",
            must_answer_topics=["policy details"],
            must_refuse_topics=[],
            document_inventory=[],
        ),
        report_markdown="Run completed.",
    )


def _create_run(client, *, filename="policy.txt", content=b"Policy rules are available to staff."):
    return client.post(
        "/factory/runs",
        data={"brief": "Answer questions from this policy."},
        files=[("files", (filename, content, "text/plain"))],
    )


def test_health_and_factory_run_lifecycle_persist_status_and_result(
    api_client, monkeypatch
):
    _override_clients(_clients())
    run_calls = []

    def fake_run_factory(brief, docs_dir, out_dir, **kwargs):
        run_calls.append((brief, docs_dir, out_dir, kwargs))
        return _factory_result()

    monkeypatch.setattr(api, "run_factory", fake_run_factory)

    assert api_client.get("/health").json() == {"status": "ok"}
    created = _create_run(api_client)
    assert created.status_code == 201
    run_id = created.json()["id"]
    assert created.json()["status"] == "awaiting_answers"
    assert created.json()["questions"] == ["Who is the intended audience?"]

    invalid = api_client.post(
        f"/factory/runs/{run_id}/answers",
        json={"answers": {"unexpected question": "Employees"}},
    )
    assert invalid.status_code == 422
    assert api_client.get(f"/factory/runs/{run_id}").json()["status"] == "awaiting_answers"

    completed = api_client.post(
        f"/factory/runs/{run_id}/answers",
        json={"answers": {"Who is the intended audience?": "Shore staff"}},
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    assert completed.json()["result"]["report_markdown"] == "Run completed."
    assert run_calls[0][3]["clarifying_questions"] == ["Who is the intended audience?"]
    assert run_calls[0][3]["answers"] == {
        "Who is the intended audience?": "Shore staff"
    }

    again = api_client.post(
        f"/factory/runs/{run_id}/answers",
        json={"answers": []},
    )
    assert again.status_code == 409
    fetched = api_client.get(f"/factory/runs/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "completed"
    assert fetched.json()["result"]["report_markdown"] == "Run completed."


def test_factory_run_rejects_missing_unsupported_and_duplicate_uploads(api_client):
    _override_clients(_clients())

    missing = api_client.post(
        "/factory/runs",
        data={"brief": "A valid brief."},
    )
    assert missing.status_code == 422

    unsupported = _create_run(api_client, filename="payload.exe")
    assert unsupported.status_code == 415

    duplicate = api_client.post(
        "/factory/runs",
        data={"brief": "A valid brief."},
        files=[
            ("files", ("policy.txt", b"first document", "text/plain")),
            ("files", ("POLICY.TXT", b"second document", "text/plain")),
        ],
    )
    assert duplicate.status_code == 422


def test_failed_pipeline_is_recorded_and_reported_as_bad_gateway(
    api_client, monkeypatch
):
    _override_clients(_clients())
    created = _create_run(api_client)
    run_id = created.json()["id"]

    def fail_run_factory(*args, **kwargs):
        raise api.GroqAPIError("mock provider unavailable")

    monkeypatch.setattr(api, "run_factory", fail_run_factory)
    response = api_client.post(
        f"/factory/runs/{run_id}/answers",
        json={"answers": ["Shore staff"]},
    )

    assert response.status_code == 502
    assert "mock provider unavailable" in response.json()["detail"]
    failed = api_client.get(f"/factory/runs/{run_id}").json()
    assert failed["status"] == "failed"
    assert "mock provider unavailable" in failed["error"]


def test_factory_run_without_clarifications_continues_immediately(api_client, monkeypatch):
    _override_clients(_clients(IntakeLLM([])))
    calls = []

    def fake_run_factory(brief, docs_dir, out_dir, **kwargs):
        calls.append(kwargs)
        return _factory_result()

    monkeypatch.setattr(api, "run_factory", fake_run_factory)
    response = _create_run(api_client)

    assert response.status_code == 201
    assert response.json()["status"] == "completed"
    assert response.json()["questions"] == []
    assert calls[0]["clarifying_questions"] == []
    assert calls[0]["answers"] == {}


def test_intake_generation_failure_is_saved_with_retrievable_run_id(api_client):
    class FailingIntakeLLM:
        def complete_json(self, *, system, user, model=None):
            raise api.GroqAPIError("mock intake provider unavailable")

    _override_clients(_clients(FailingIntakeLLM()))

    response = _create_run(api_client)

    assert response.status_code == 502
    run_id = response.json()["detail"]["run_id"]
    assert response.json()["detail"]["message"] == "mock intake provider unavailable"
    failed = api_client.get(f"/factory/runs/{run_id}")
    assert failed.status_code == 200
    assert failed.json()["status"] == "failed"


def test_run_lookup_returns_not_found_for_unknown_id(api_client):
    assert api_client.get("/factory/runs/not-a-run").status_code == 404
    assert (
        api_client.post(
            "/factory/runs/not-a-run/answers",
            json={"answers": []},
        ).status_code
        == 404
    )


class ChatLLM:
    def complete_json(self, *, system, user, model=None):
        return {
            "answer": "Annual leave is 24 days for shore staff.",
            "citations": [
                {
                    "source": "policy.txt",
                    "quote": "Annual leave is 24 days for shore staff.",
                }
            ],
            "refused": False,
            "tool_calls": [],
        }


class ChatStore:
    def __init__(self, path, collection_name, embedding):
        pass

    def query(self, text, top_k):
        return [
            RetrievedChunk(
                source="policy.txt",
                text="Annual leave is 24 days for shore staff.",
                chunk_id="policy.txt::0",
            )
        ]


def test_chat_endpoint_reuses_generic_runner_and_restricts_agent_paths(
    api_client, monkeypatch, tmp_path
):
    _override_clients(_clients(ChatLLM()))
    run_dir = tmp_path / "api-data" / "generated-run"
    chroma_dir = run_dir / "chroma"
    documents_dir = run_dir / "documents"
    chroma_dir.mkdir(parents=True)
    documents_dir.mkdir()
    monkeypatch.setattr(api, "VectorStore", ChatStore)
    monkeypatch.setattr(api, "build_embedding", lambda backend: None)
    definition = AgentDefinition(
        name="HR assistant",
        system_prompt="Answer from policy evidence.",
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract={"answer": "string"},
        must_answer=["leave"],
        must_refuse=[],
        collection_name="hr",
        chroma_path=str(chroma_dir),
        documents_dir=str(documents_dir),
    )

    response = api_client.post(
        "/chat",
        json={"agent": definition.model_dump(mode="json"), "message": "How much leave?"},
    )

    assert response.status_code == 200
    assert response.json()["reply"]["answer"] == "Annual leave is 24 days for shore staff."
    assert response.json()["reply"]["citations"][0]["source"] == "policy.txt"

    definition.chroma_path = str(tmp_path / "outside" / "chroma")
    denied = api_client.post(
        "/chat",
        json={"agent": definition.model_dump(mode="json"), "message": "How much leave?"},
    )
    assert denied.status_code == 403


def test_chat_endpoint_accepts_agents_inside_explicit_trusted_root(
    api_client, monkeypatch, tmp_path
):
    _override_clients(_clients(ChatLLM()))
    trusted_root = tmp_path / "trusted-agents"
    run_dir = trusted_root / "hr-demo"
    chroma_dir = run_dir / "chroma"
    documents_dir = run_dir / "documents"
    chroma_dir.mkdir(parents=True)
    documents_dir.mkdir()
    monkeypatch.setenv(api.AGENT_ROOTS_ENV, str(trusted_root))
    monkeypatch.setattr(api, "VectorStore", ChatStore)
    monkeypatch.setattr(api, "build_embedding", lambda backend: None)
    definition = AgentDefinition(
        name="HR assistant",
        system_prompt="Answer from policy evidence.",
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract={"answer": "string"},
        must_answer=["leave"],
        must_refuse=[],
        collection_name="hr",
        chroma_path=str(chroma_dir),
        documents_dir=str(documents_dir),
    )

    response = api_client.post(
        "/chat",
        json={"agent": definition.model_dump(mode="json"), "message": "How much leave?"},
    )

    assert response.status_code == 200


def test_chat_endpoint_passes_configured_model_to_groq_transport(
    api_client, monkeypatch, tmp_path
):
    configured_model = "openai/gpt-oss-20b"
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", configured_model)
    monkeypatch.delenv("GROQ_JUDGE_MODEL", raising=False)
    requested_models = []

    def transport(messages, model, json_mode):
        requested_models.append(model)
        assert json_mode
        return (
            '{"answer":"Annual leave is 24 days for shore staff.",'
            '"citations":[{"source":"policy.txt",'
            '"quote":"Annual leave is 24 days for shore staff."}],'
            '"refused":false,"tool_calls":[]}'
        )

    def groq_client_factory(settings, *, model=None):
        from forgeai.llm.groq_client import GroqClient

        return GroqClient(settings, model=model, transport=transport)

    monkeypatch.setattr(api, "GroqClient", groq_client_factory)
    monkeypatch.setattr(api, "VectorStore", ChatStore)
    monkeypatch.setattr(api, "build_embedding", lambda backend: None)
    run_dir = tmp_path / "api-data" / "configured-model-run"
    chroma_dir = run_dir / "chroma"
    documents_dir = run_dir / "documents"
    chroma_dir.mkdir(parents=True)
    documents_dir.mkdir()
    definition = AgentDefinition(
        name="HR assistant",
        system_prompt="Answer from policy evidence.",
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract={"answer": "string"},
        must_answer=["leave"],
        must_refuse=[],
        collection_name="hr",
        chroma_path=str(chroma_dir),
        documents_dir=str(documents_dir),
    )

    response = api_client.post(
        "/chat",
        json={"agent": definition.model_dump(mode="json"), "message": "How much leave?"},
    )

    assert response.status_code == 200
    assert requested_models == [configured_model]


def test_missing_groq_key_is_reported_as_service_unavailable(api_client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    response = _create_run(api_client)

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]
