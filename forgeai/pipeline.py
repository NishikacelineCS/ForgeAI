"""End-to-end factory. Every stage reads the previous artifact and writes its own."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from forgeai.config import Settings, get_settings
from forgeai.errors import ForgeAIError
from forgeai.evals.generator import generate_eval_set
from forgeai.evals.runner import run_suite
from forgeai.generation.agent_generator import generate_agent
from forgeai.groundability.guard import apply_groundability
from forgeai.intake.doc_inspector import inventory, load_documents
from forgeai.intake.interviewer import collect_answers, propose_questions, write_requirements
from forgeai.llm.groq_client import GroqClient
from forgeai.optimizer.loop import run_optimizer
from forgeai.rag.embeddings import build_embedding
from forgeai.rag.store import VectorStore
from forgeai.reporting.report import render_report
from forgeai.runtime.chat_runner import answer_question
from forgeai.schemas import FactoryRunResult


def run_factory(
    brief: str,
    docs_dir: Path,
    out_dir: Path,
    *,
    answers: dict | list | None = None,
    interactive: bool = False,
    clarifying_questions: list[str] | None = None,
    llm: GroqClient | None = None,
    judge_llm: GroqClient | None = None,
    settings: Settings | None = None,
) -> FactoryRunResult:
    if not str(brief).strip():
        raise ForgeAIError("The brief is empty.")
    settings = settings or get_settings(require_api_key=llm is None)
    llm = llm or GroqClient(settings)
    judge_llm = judge_llm or GroqClient(settings, model=settings.groq_judge_model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(Path(docs_dir))
    items = inventory(documents)
    questions = (
        propose_questions(llm, brief, items)
        if clarifying_questions is None
        else clarifying_questions
    )
    if len(questions) > 5:
        raise ForgeAIError("At most 5 clarifying questions are allowed.")
    exchanges, assumptions = collect_answers(questions, answers, interactive)
    requirements = write_requirements(llm, brief, items, exchanges, assumptions)
    requirements = apply_groundability(llm, requirements, documents)
    _write_model(out_dir / "requirements.json", requirements)

    if not requirements.proceed:
        report = render_report(requirements, None, None, [], [])
        (out_dir / "report.md").write_text(report, encoding="utf-8")
        return FactoryRunResult(requirements=requirements, report_markdown=report)

    collection_name = "forge" + uuid.uuid4().hex[:12]
    chroma_path = out_dir / "chroma"
    agent = generate_agent(
        llm,
        requirements,
        documents,
        collection_name=collection_name,
        chroma_path=str(chroma_path.resolve()),
        documents_dir=str(Path(docs_dir).resolve()),
    )
    embedding = build_embedding(settings.embedding_backend)
    store = VectorStore(chroma_path, collection_name, embedding)
    eval_set = generate_eval_set(llm, documents, requirements)
    _write_model(out_dir / "eval_set.json", eval_set)

    def evaluate(definition):
        store.replace_documents(
            documents,
            definition.retrieval.chunk_size,
            definition.retrieval.chunk_overlap,
        )
        return run_suite(llm, judge_llm, definition, eval_set, store, answer_question)

    agent, scorecards, iterations = run_optimizer(
        agent,
        eval_set,
        evaluate,
        max_iterations=settings.max_optimizer_iterations,
    )
    report = render_report(requirements, agent, eval_set, scorecards, iterations)
    _write_model(out_dir / "agent.json", agent)
    _write_json(out_dir / "scorecards.json", [card.model_dump(mode="json") for card in scorecards])
    _write_json(out_dir / "iterations.json", [item.model_dump(mode="json") for item in iterations])
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return FactoryRunResult(
        requirements=requirements,
        agent=agent,
        eval_set=eval_set,
        iterations=iterations,
        scorecards=scorecards,
        report_markdown=report,
    )


def _write_model(path: Path, model) -> None:
    _write_json(path, model.model_dump(mode="json"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
