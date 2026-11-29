"""Tests for document loading, intake, and the groundability guard."""

from pathlib import Path

import pytest
from fpdf import FPDF

from forgeai.errors import EmptyDocumentsError, MalformedLLMResponse, MissingDocumentsError
from forgeai.groundability.guard import apply_groundability, lexical_quote
from forgeai.intake.doc_inspector import load_documents
from forgeai.intake.interviewer import collect_answers, propose_questions, write_requirements
from forgeai.schemas import DocumentInventoryItem, LoadedDocument, RequirementsDocument


LEAVE = (
    "Annual leave is 24 days for shore staff. "
    "Leave requests must be filed five working days in advance. "
    "Unused leave up to five days may carry into the next year."
)


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete_json(self, *, system, user, model=None):
        if not self.responses:
            raise AssertionError("Scripted LLM ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_missing_and_empty_folders(tmp_path: Path):
    with pytest.raises(MissingDocumentsError):
        load_documents(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(EmptyDocumentsError):
        load_documents(empty)
    (empty / "notes.bin").write_bytes(b"\x00\x01")
    with pytest.raises(EmptyDocumentsError):
        load_documents(empty)


def test_loads_text_csv_and_pdf(tmp_path: Path):
    (tmp_path / "leave.txt").write_text(LEAVE, encoding="utf-8")
    (tmp_path / "parts.csv").write_text(
        "part_id,name,price\nSP-1,Impeller,12.50\n",
        encoding="utf-8",
    )
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, "Travel expenses need a receipt above 25 dollars.")
    pdf.output(str(tmp_path / "expenses.pdf"))

    documents = load_documents(tmp_path)
    by_name = {doc.source: doc.text for doc in documents}
    assert "24 days" in by_name["leave.txt"]
    assert "part_id: SP-1" in by_name["parts.csv"]
    assert "receipt" in by_name["expenses.pdf"].lower() or "Travel" in by_name["expenses.pdf"]


def test_propose_questions_caps_at_five():
    llm = ScriptedLLM([{"questions": [f"Question {i}?" for i in range(9)]}])
    items = [DocumentInventoryItem(source="leave.txt", kind="txt", chars=10, excerpt="leave")]
    questions = propose_questions(llm, "Answer HR questions.", items)
    assert len(questions) == 5
    assert questions[0] == "Question 0?"


def test_unanswered_questions_become_assumptions():
    exchanges, assumptions = collect_answers(["Who is the audience?"], None, interactive=False)
    assert exchanges == []
    assert any("audience" in item for item in assumptions)


def test_write_requirements_rejects_missing_topics():
    llm = ScriptedLLM([{"scope": "s", "audience": "a", "tone": "t", "must_answer_topics": []}])
    items = [DocumentInventoryItem(source="leave.txt", kind="txt", chars=10, excerpt="leave")]
    with pytest.raises(MalformedLLMResponse):
        write_requirements(llm, "brief", items, [], [])


def test_lexical_quote_finds_leave_sentence():
    documents = [LoadedDocument(source="leave.txt", kind="txt", text=LEAVE)]
    found = lexical_quote("annual leave", documents)
    assert found is not None
    assert found[0] == "leave.txt"
    assert "24 days" in found[1]


def test_groundability_moves_unsupported_topic_and_stops_when_all_fail():
    documents = [LoadedDocument(source="leave.txt", kind="txt", text=LEAVE)]
    requirements = write_requirements(
        ScriptedLLM(
            [
                {
                    "scope": "Answer leave questions for shore staff.",
                    "audience": "Shore staff",
                    "tone": "Plain",
                    "must_answer_topics": ["annual leave", "shuttle bus timetable"],
                    "must_refuse_topics": ["medical advice"],
                    "assumptions": [],
                }
            ]
        ),
        "Answer leave questions.",
        [DocumentInventoryItem(source="leave.txt", kind="txt", chars=len(LEAVE), excerpt=LEAVE)],
        [],
        [],
    )
    guarded = apply_groundability(
        ScriptedLLM(
            [
                {
                    "status": "supported",
                    "quote": "Annual leave is 24 days for shore staff.",
                    "reason": "The leave rule is stated.",
                },
                {
                    "status": "supported",
                    "quote": "The shuttle runs every hour.",
                    "reason": "Invented quote.",
                },
            ]
        ),
        requirements,
        documents,
    )
    assert guarded.must_answer_topics == ["annual leave"]
    assert "shuttle bus timetable" in guarded.must_refuse_topics
    assert guarded.proceed is True
    unsupported = [item for item in guarded.groundability if item.status == "unsupported"]
    assert unsupported[0].quote is None

    stopped = apply_groundability(
        ScriptedLLM(
            [
                {"status": "unsupported", "quote": None, "reason": "No shuttle policy."},
            ]
        ),
        requirements.model_copy(update={"must_answer_topics": ["shuttle bus timetable"]}),
        documents,
    )
    assert stopped.proceed is False
    assert stopped.stop_reason
    assert stopped.must_answer_topics == []


def test_groundability_attributes_model_quote_to_its_actual_source():
    documents = [
        LoadedDocument(
            source="topic.txt",
            kind="txt",
            text="Monthly payroll is processed on the final business day each month.",
        ),
        LoadedDocument(
            source="quoted-policy.txt",
            kind="txt",
            text="Payroll closes on the final business day each month.",
        ),
    ]
    requirements = RequirementsDocument(
        brief="Answer payroll date questions.",
        scope="Payroll dates",
        audience="Staff",
        tone="Direct",
        must_answer_topics=["payroll dates"],
        must_refuse_topics=[],
        document_inventory=[],
    )

    guarded = apply_groundability(
        ScriptedLLM(
            [
                {
                    "status": "supported",
                    "quote": "Payroll closes on the final business day each month.",
                    "reason": "The date is stated.",
                }
            ]
        ),
        requirements,
        documents,
    )

    assert guarded.groundability[0].status == "supported"
    assert guarded.groundability[0].source == "quoted-policy.txt"
