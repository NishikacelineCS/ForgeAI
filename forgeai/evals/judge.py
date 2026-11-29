"""LLM judge. One binary criterion per call. It does not override the deterministic gate."""

from __future__ import annotations

from forgeai.errors import GroqAPIError, MalformedLLMResponse
from forgeai.generation.prompt_loader import load_prompt
from forgeai.llm.parsing import expect_object
from forgeai.schemas import CriterionResult, EvalCase, TurnTrace

CRITERIA = ("grounded", "fact_match", "correct_refusal")


def judge_case(llm, case: EvalCase, trace: TurnTrace) -> tuple[bool | None, list[CriterionResult]]:
    """Return (judge_pass, criteria). judge_pass is None when a judge call fails."""
    context = "\n".join(chunk.text for chunk in trace.retrieved)[:4000]
    tools = "\n".join(item.output for item in trace.tool_results)[:1500]
    reply = (trace.reply.answer or "")[:800]
    results: list[CriterionResult] = []
    for criterion in CRITERIA:
        user = (
            f"CRITERION: {criterion}\n"
            f"EXPECTED_BEHAVIOR: {case.expected_behavior}\n"
            f"EXPECTED_FACTS: {case.expected_facts}\n"
            f"CONTEXT:\n{context}\n"
            f"TOOL_RESULTS:\n{tools or '(none)'}\n"
            f"AGENT_REPLY:\n{reply}\n"
            f"REFUSED: {trace.reply.refused}\n"
        )
        try:
            data = expect_object(
                llm.complete_json(system=load_prompt("judge.md"), user=user),
                "Judge",
            )
        except (MalformedLLMResponse, GroqAPIError) as exc:
            results.append(
                CriterionResult(
                    name=criterion,
                    passed=False,
                    reason=f"Judge call failed: {exc}",
                    source="judge",
                )
            )
            return None, results
        passed = data.get("pass")
        if not isinstance(passed, bool):
            results.append(
                CriterionResult(
                    name=criterion,
                    passed=False,
                    reason="Judge did not return a boolean pass field.",
                    source="judge",
                )
            )
            return None, results
        results.append(
            CriterionResult(
                name=criterion,
                passed=passed,
                reason=str(data.get("reason") or "").strip() or "No reason given.",
                source="judge",
            )
        )
    return all(item.passed for item in results), results
