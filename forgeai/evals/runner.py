"""Run every eval case through the same chat function the product uses."""

from __future__ import annotations

from forgeai.errors import ForgeAIError, MalformedLLMResponse
from forgeai.evals.checks import grade_case, verdict_from_grade
from forgeai.evals.judge import judge_case
from forgeai.schemas import AgentDefinition, CaseVerdict, EvalCase, EvalSet, FailureCategory, Scorecard


def run_suite(llm, judge_llm, definition: AgentDefinition, eval_set: EvalSet, store, answer_fn) -> Scorecard:
    verdicts: list[CaseVerdict] = []
    for case in eval_set.cases:
        verdicts.append(_score_case(llm, judge_llm, definition, case, store, answer_fn))
    passes = sum(1 for verdict in verdicts if verdict.official_pass)
    judged = [verdict.judge_pass for verdict in verdicts if verdict.judge_pass is not None]
    categories: dict[str, int] = {}
    for verdict in verdicts:
        if verdict.failure_category is not None:
            key = verdict.failure_category.value
            categories[key] = categories.get(key, 0) + 1
    total = len(verdicts)
    return Scorecard(
        iteration=0,
        total=total,
        deterministic_passes=passes,
        judge_passes=sum(1 for item in judged if item),
        judge_ran=len(judged),
        disagreements=sum(1 for verdict in verdicts if verdict.disagreement),
        pass_rate=(passes / total) if total else 0.0,
        by_category=categories,
        verdicts=verdicts,
    )


def _score_case(llm, judge_llm, definition, case: EvalCase, store, answer_fn) -> CaseVerdict:
    try:
        trace = answer_fn(llm, definition, case.question, store)
    except (ForgeAIError, MalformedLLMResponse) as exc:
        return CaseVerdict(
            case_id=case.id,
            case_type=case.type,
            deterministic_pass=False,
            judge_pass=None,
            official_pass=False,
            disagreement=False,
            failure_category=FailureCategory.prompt_defect,
            reasons=[f"Agent run failed: {exc}"],
        )
    passed, category, reasons, criteria = grade_case(case, trace)
    judge_pass, judge_criteria = judge_case(judge_llm, case, trace)
    return verdict_from_grade(case, passed, category, reasons, criteria, judge_pass, judge_criteria)
