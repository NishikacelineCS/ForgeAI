"""Intake interviewer. At most five clarifying questions, then a requirements document."""

from __future__ import annotations

from forgeai.errors import MalformedLLMResponse
from forgeai.generation.prompt_loader import load_prompt
from forgeai.llm.parsing import expect_object
from forgeai.schemas import (
    ClarifyingExchange,
    DocumentInventoryItem,
    RequirementsDocument,
)


def propose_questions(llm, brief: str, items: list[DocumentInventoryItem]) -> list[str]:
    data = expect_object(
        llm.complete_json(
            system=load_prompt("intake_questions.md"),
            user=_inventory_user(brief, items),
        ),
        "Clarifying questions",
    )
    raw = data.get("questions", [])
    if not isinstance(raw, list):
        raise MalformedLLMResponse("Clarifying questions must be a list.")
    questions: list[str] = []
    for item in raw:
        text = item.get("question") if isinstance(item, dict) else str(item)
        text = str(text).strip()
        if text and text not in questions:
            questions.append(text)
        if len(questions) == 5:
            break
    return questions


def collect_answers(
    questions: list[str],
    answers: dict | list | None,
    interactive: bool,
) -> tuple[list[ClarifyingExchange], list[str]]:
    """Match answers to questions. Unanswered non-interactive questions become assumptions."""
    provided = _normalize_answers(questions, answers)
    exchanges: list[ClarifyingExchange] = []
    assumptions: list[str] = []
    for question in questions:
        answer = provided.get(question, "").strip()
        if not answer and interactive:
            answer = input(f"{question}\n> ").strip()
        if answer:
            exchanges.append(ClarifyingExchange(question=question, answer=answer))
        else:
            assumptions.append(f"Unanswered clarifying question, left open: {question}")
    if not questions:
        assumptions.append("The brief and document list were enough. No clarifying question was asked.")
    return exchanges, assumptions


def write_requirements(
    llm,
    brief: str,
    items: list[DocumentInventoryItem],
    exchanges: list[ClarifyingExchange],
    assumptions: list[str],
) -> RequirementsDocument:
    payload = expect_object(
        llm.complete_json(
            system=load_prompt("requirements.md"),
            user=_requirements_user(brief, items, exchanges, assumptions),
        ),
        "Requirements",
    )
    topics = _string_list(payload.get("must_answer_topics"), "must_answer_topics")
    refusals = _string_list(payload.get("must_refuse_topics"), "must_refuse_topics")
    model_assumptions = _string_list(payload.get("assumptions", []), "assumptions")
    if not topics:
        raise MalformedLLMResponse("Requirements must include at least one must-answer topic.")
    return RequirementsDocument(
        brief=brief.strip(),
        scope=str(payload.get("scope", "")).strip() or brief.strip(),
        audience=str(payload.get("audience", "")).strip() or "Not specified",
        tone=str(payload.get("tone", "")).strip() or "Clear and direct",
        must_answer_topics=topics,
        must_refuse_topics=refusals,
        document_inventory=items,
        assumptions=_unique(assumptions + model_assumptions),
        clarifying_qa=exchanges,
    )


def _inventory_user(brief: str, items: list[DocumentInventoryItem]) -> str:
    lines = [f"BRIEF:\n{brief.strip()}", "", "DOCUMENTS:"]
    for item in items:
        lines.append(f"- {item.source} ({item.kind}, {item.chars} chars)")
        lines.append(f"  Excerpt: {item.excerpt}")
    return "\n".join(lines)


def _requirements_user(brief, items, exchanges, assumptions) -> str:
    qa = "\n".join(f"Q: {item.question}\nA: {item.answer}" for item in exchanges) or "(none)"
    assumed = "\n".join(f"- {item}" for item in assumptions) or "(none)"
    return (
        f"{_inventory_user(brief, items)}\n\nCLARIFYING ANSWERS:\n{qa}\n\n"
        f"ASSUMPTIONS ALREADY RECORDED:\n{assumed}"
    )


def _normalize_answers(questions: list[str], answers: dict | list | None) -> dict[str, str]:
    if answers is None:
        return {}
    if isinstance(answers, list):
        return {
            questions[index]: str(answer)
            for index, answer in enumerate(answers)
            if index < len(questions)
        }
    if isinstance(answers, dict):
        return {str(key): str(value) for key, value in answers.items()}
    raise MalformedLLMResponse("Answers must be a list or a mapping of question to answer.")


def _string_list(value, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise MalformedLLMResponse(f"{name} must be a list of strings.")
    cleaned = []
    for item in value:
        text = str(item).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _unique(items: list[str]) -> list[str]:
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result
