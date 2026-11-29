from datetime import date
from pathlib import Path

import httpx
import pytest

from forgeai.errors import AgentRunError, ForgeAIError
from forgeai.reporting.report import render_report
from forgeai.runtime.chat_runner import answer_question
from forgeai.schemas import (
    AgentDefinition,
    CaseVerdict,
    EvalCase,
    EvalCaseType,
    EvalSet,
    FailureCategory,
    IterationLog,
    LoadedDocument,
    RequirementsDocument,
    RetrievedChunk,
    RetrievalConfig,
    Scorecard,
)
from forgeai.tools.registry import (
    allowed_tools,
    calculator,
    csv_lookup,
    current_date,
    execute_tool,
    filter_tools,
)


def _requirements():
    return RequirementsDocument(
        brief="Look up catalogue prices, calculate quantities, check weather today.",
        scope="Parts and ordering",
        audience="Procurement staff",
        tone="Direct",
        must_answer_topics=["part prices and order quantities"],
        must_refuse_topics=[],
        document_inventory=[],
    )


def test_tool_selection_is_justified_and_filters_model_proposals(tmp_path):
    (tmp_path / "catalogue.csv").write_text("part_id,name,price\nP-1,Bolt,2.50\n", encoding="utf-8")
    documents = [LoadedDocument(source="catalogue.csv", kind="csv", text="part_id: P-1")]

    justified = allowed_tools(_requirements().brief, _requirements(), documents)
    selected = filter_tools(
        ["weather", "calculator", "weather", "unknown", "csv_lookup", "current_date"],
        justified,
    )

    assert justified == ["csv_lookup", "calculator", "weather", "current_date"]
    assert selected == ["weather", "calculator", "csv_lookup", "current_date"]
    assert allowed_tools(_requirements().brief, _requirements(), []) == [
        "calculator",
        "weather",
        "current_date",
    ]


def test_csv_calculator_and_date_tools_execute_real_operations(tmp_path):
    (tmp_path / "catalogue.csv").write_text(
        "part_id,name,price\nP-1,Bolt,2.50\nP-2,Nut,1.25\n",
        encoding="utf-8",
    )

    assert "P-1" in csv_lookup(tmp_path, "p-1")
    assert calculator("(2 + 3) * 4") == "20"
    assert "accepts only numbers" in calculator("__import__('os')")
    assert current_date(date(2026, 11, 28)) == "2026-11-28"
    assert execute_tool(
        "csv_lookup",
        {"query": "P-2"},
        tmp_path,
        allowed=["csv_lookup"],
    ).find("Nut") >= 0
    with pytest.raises(ForgeAIError, match="not attached"):
        execute_tool("calculator", {"expression": "1 + 1"}, tmp_path, allowed=[])


def test_weather_tool_uses_geocoding_and_current_conditions(monkeypatch):
    responses = [
        {"results": [{"name": "Wellington", "latitude": -41.3, "longitude": 174.8}]},
        {"current": {"temperature_2m": 14.2, "wind_speed_10m": 9.1}},
    ]
    urls = []

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    def fake_get(url, **kwargs):
        urls.append(url)
        return Response(responses.pop(0))

    monkeypatch.setattr(httpx, "get", fake_get)

    result = execute_tool("weather", {"location": "Wellington"}, ".", allowed=["weather"])

    assert "Wellington" in result
    assert "14.2 C" in result
    assert "9.1 km/h" in result
    assert len(urls) == 2


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.queries = []

    def query(self, text, top_k):
        self.queries.append((text, top_k))
        return self.chunks[:top_k]


class ChatLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.users = []

    def complete_json(self, *, system, user, model=None):
        self.users.append(user)
        return self.responses.pop(0)


def _definition(tmp_path, tools=()):
    return AgentDefinition(
        name="Generic agent",
        system_prompt="Use retrieved context and tools.",
        retrieval=RetrievalConfig(top_k=2),
        tools=list(tools),
        output_contract={"answer": "string"},
        must_answer=["policy"],
        must_refuse=[],
        collection_name="collection",
        chroma_path=str(tmp_path / "chroma"),
        documents_dir=str(tmp_path),
    )


def test_chat_runner_answers_a_question_with_retrieved_citation(tmp_path):
    chunk = RetrievedChunk(
        source="policy.txt",
        text="Annual leave is 24 days for shore staff.",
        chunk_id="policy.txt::0",
    )
    llm = ChatLLM(
        [
            {
                "answer": "Annual leave is 24 days for shore staff.",
                "citations": [{"source": "policy.txt", "quote": chunk.text}],
                "refused": False,
                "tool_calls": [],
            }
        ]
    )
    store = FakeStore([chunk])

    result = answer_question(llm, _definition(tmp_path), "How much annual leave?", store)

    assert result.reply.answer == "Annual leave is 24 days for shore staff."
    assert result.reply.citations[0].source == "policy.txt"
    assert store.queries == [("How much annual leave?", 2)]


def test_chat_runner_executes_attached_tool_then_uses_its_result(tmp_path):
    llm = ChatLLM(
        [
            {
                "answer": "",
                "citations": [],
                "refused": False,
                "tool_calls": [
                    {"name": "calculator", "arguments": {"expression": "3 * 4"}}
                ],
            },
            {
                "answer": "The total is 12.",
                "citations": [],
                "refused": False,
                "tool_calls": [],
            },
        ]
    )

    result = answer_question(
        llm,
        _definition(tmp_path, tools=["calculator"]),
        "What is 3 times 4?",
        FakeStore([]),
    )

    assert result.reply.answer == "The total is 12."
    assert result.tool_results[0].output == "12"
    assert "calculator: 12" in llm.users[1]


def test_chat_runner_ignores_unattached_tool_calls_and_rejects_empty_question(tmp_path):
    llm = ChatLLM(
        [
            {
                "answer": "No tool was attached.",
                "citations": [],
                "refused": False,
                "tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}],
            }
        ]
    )

    result = answer_question(llm, _definition(tmp_path), "Use a calculator.", FakeStore([]))

    assert result.reply.answer == "No tool was attached."
    assert result.tool_results == []
    with pytest.raises(AgentRunError, match="empty"):
        answer_question(llm, _definition(tmp_path), "  ", FakeStore([]))


def test_report_uses_actual_scorecard_and_iteration_results():
    requirements = _requirements()
    definition = _definition(Path("."))
    eval_set = EvalSet(
        cases=[
            EvalCase(
                id="a-1",
                type=EvalCaseType.answerable,
                question="How much leave?",
                expected_sources=["policy.txt"],
                expected_facts=["Annual leave is 24 days for shore staff."],
                expected_behavior="answer",
            ),
            EvalCase(
                id="r-1",
                type=EvalCaseType.refusal,
                question="What is the private diagnosis?",
                expected_sources=[],
                expected_behavior="refuse",
            ),
        ]
    )
    verdicts = [
        CaseVerdict(
            case_id="a-1",
            case_type=EvalCaseType.answerable,
            deterministic_pass=True,
            official_pass=True,
        ),
        CaseVerdict(
            case_id="r-1",
            case_type=EvalCaseType.refusal,
            deterministic_pass=False,
            judge_pass=True,
            official_pass=False,
            disagreement=True,
            failure_category=FailureCategory.wrong_refusal,
            reasons=["The agent answered an out-of-scope question."],
        ),
    ]
    scorecard = Scorecard(
        iteration=1,
        total=2,
        deterministic_passes=1,
        judge_passes=2,
        judge_ran=2,
        disagreements=1,
        pass_rate=0.5,
        by_category={"wrong_refusal": 1},
        verdicts=verdicts,
    )
    iteration = IterationLog(
        iteration=1,
        category=FailureCategory.wrong_refusal,
        what_changed="Added refusal guidance.",
        why="The agent answered an out-of-scope question.",
        case_ids=["r-1"],
        score_before=0.5,
        score_after=0.5,
        pass_before=1,
        pass_after=1,
        total=2,
    )

    report = render_report(requirements, definition, eval_set, [scorecard], [iteration])

    assert "1/2 (50.0%) deterministic passes" in report
    assert "Judge passes: 2/2" in report
    assert "disagreed with the deterministic gate on 1 cases" in report
    assert "1 of 2 cases still fail" in report
    assert "The agent answered an out-of-scope question." in report
