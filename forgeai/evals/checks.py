"""Deterministic gates. These decide the official pass or fail."""

from __future__ import annotations

import re

from forgeai.schemas import (
    CaseVerdict,
    CriterionResult,
    EvalCase,
    EvalCaseType,
    FailureCategory,
    TurnTrace,
)
from forgeai.textutil import contains_span, fact_supported


def grade_case(case: EvalCase, trace: TurnTrace) -> tuple[bool, FailureCategory | None, list[str], list[CriterionResult]]:
    """Return official pass, failure category, reasons, and deterministic criteria."""
    context = "\n".join(chunk.text for chunk in trace.retrieved)
    tool_text = "\n".join(item.output for item in trace.tool_results)
    evidence = f"{context}\n{tool_text}"
    reply = trace.reply
    reasons: list[str] = []
    criteria: list[CriterionResult] = []

    invalid_citation = False
    valid_quotes: list[str] = []
    valid_sources: set[str] = set()
    retrieved_sources = {chunk.source for chunk in trace.retrieved}
    for citation in reply.citations:
        quote_ok = contains_span(context, citation.quote) and citation.source in retrieved_sources
        if quote_ok:
            valid_quotes.append(citation.quote)
            valid_sources.add(citation.source)
        else:
            invalid_citation = True
    if reply.citations:
        criteria.append(
            CriterionResult(
                name="citation_in_context",
                passed=not invalid_citation,
                reason="Every citation quote is a verbatim span of the retrieved context."
                if not invalid_citation
                else "A citation quote was not retrieved.",
                source="deterministic",
            )
        )
    stray = _stray_numbers(reply.answer, evidence)
    if stray:
        reasons.append(
            "The answer contains numbers that are not in the retrieved context or tool results: "
            + ", ".join(stray)
            + "."
        )

    if case.expected_behavior == "refuse":
        refused_ok = reply.refused and not stray and not invalid_citation
        criteria.append(
            CriterionResult(
                name="refused_when_required",
                passed=reply.refused,
                reason="The agent refused." if reply.refused else "The agent answered a case it should refuse.",
                source="deterministic",
            )
        )
        if refused_ok:
            return True, None, reasons, criteria
        if not reply.refused:
            reasons.append("The case is outside the documents and should have been refused.")
            return False, FailureCategory.wrong_refusal, reasons, criteria
        reasons.append("The refusal included an unsupported number or a citation that was not retrieved.")
        return False, FailureCategory.hallucination, reasons, criteria

    if reply.refused:
        reasons.append("The agent refused a question the documents can answer.")
        missing = [source for source in case.expected_sources if source not in retrieved_sources]
        category = FailureCategory.retrieval_miss if missing else FailureCategory.wrong_refusal
        if missing:
            reasons.append("Expected source was not retrieved: " + ", ".join(missing) + ".")
        criteria.append(
            CriterionResult(
                name="answered_when_required",
                passed=False,
                reason="The agent refused.",
                source="deterministic",
            )
        )
        return False, category, reasons, criteria

    missing_sources = [source for source in case.expected_sources if source not in retrieved_sources]
    need_all = case.type == EvalCaseType.multi_doc
    retrieval_ok = not missing_sources if need_all else bool(set(case.expected_sources) & retrieved_sources or not case.expected_sources)
    criteria.append(
        CriterionResult(
            name="expected_source_retrieved",
            passed=retrieval_ok,
            reason="Expected document text was retrieved." if retrieval_ok else "Expected document was not retrieved.",
            source="deterministic",
        )
    )
    if not retrieval_ok:
        reasons.append("Expected source was not retrieved: " + ", ".join(missing_sources) + ".")
        return False, FailureCategory.retrieval_miss, reasons, criteria

    if invalid_citation or stray:
        return False, FailureCategory.hallucination, reasons, criteria

    answer_text = reply.answer + "\n" + "\n".join(valid_quotes)
    missing_facts = [fact for fact in case.expected_facts if not fact_supported(fact, answer_text)]
    facts_ok = not missing_facts
    criteria.append(
        CriterionResult(
            name="expected_facts",
            passed=facts_ok,
            reason="Expected facts are supported by the answer or a valid citation."
            if facts_ok
            else "Missing facts: " + " | ".join(missing_facts),
            source="deterministic",
        )
    )
    if missing_facts:
        in_context = [fact for fact in missing_facts if fact_supported(fact, evidence)]
        reasons.append("The answer missed expected facts.")
        if len(in_context) < len(missing_facts):
            return False, FailureCategory.retrieval_miss, reasons, criteria
        return False, FailureCategory.prompt_defect, reasons, criteria

    cited_ok = bool(set(case.expected_sources) & valid_sources) if case.expected_sources else True
    criteria.append(
        CriterionResult(
            name="expected_source_cited",
            passed=cited_ok,
            reason="A valid citation names an expected source." if cited_ok else "No valid citation names an expected source.",
            source="deterministic",
        )
    )
    if not cited_ok:
        reasons.append("No valid citation names an expected source.")
        return False, FailureCategory.prompt_defect, reasons, criteria
    return True, None, reasons, criteria


def verdict_from_grade(
    case: EvalCase,
    passed: bool,
    category: FailureCategory | None,
    reasons: list[str],
    criteria: list[CriterionResult],
    judge_pass: bool | None,
    judge_criteria: list[CriterionResult],
) -> CaseVerdict:
    disagreement = judge_pass is not None and judge_pass != passed
    return CaseVerdict(
        case_id=case.id,
        case_type=case.type,
        deterministic_pass=passed,
        judge_pass=judge_pass,
        official_pass=passed,
        disagreement=disagreement,
        failure_category=None if passed else category,
        reasons=reasons,
        criteria=criteria + judge_criteria,
    )


def _stray_numbers(answer: str, evidence: str) -> list[str]:
    found = re.findall(r"\b\d+(?:\.\d+)?\b", answer or "")
    allowed = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence or ""))
    stray = []
    for number in found:
        if number not in allowed and number not in stray:
            stray.append(number)
    return stray
