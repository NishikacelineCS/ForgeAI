"""Targeted edits. This module does not call the agent generator."""

from __future__ import annotations

from forgeai.schemas import AgentDefinition, EvalCase, FailureCategory, RetrievalConfig

CITE_RULE = (
    "PATCH hallucination: If the context and tool results do not contain the answer, refuse. "
    "Every citation quote must be copied from the context. Do not introduce a number that is not in the context."
)


def apply_patch(
    definition: AgentDefinition,
    category: FailureCategory,
    cases: list[EvalCase],
    iteration: int,
) -> tuple[AgentDefinition, str, str]:
    """Return the edited definition, what changed, and why."""
    if category == FailureCategory.retrieval_miss:
        return _patch_retrieval(definition, iteration)
    if category == FailureCategory.prompt_defect:
        return _append(definition, _prompt_defect_text(cases), category)
    if category == FailureCategory.hallucination:
        addition = CITE_RULE if CITE_RULE not in definition.system_prompt else (
            "PATCH hallucination: Before answering, check each number in the draft against the context."
        )
        return _append(definition, addition, category)
    if category == FailureCategory.wrong_refusal:
        return _append(definition, _refusal_text(cases), category)
    raise ValueError(f"Unknown failure category: {category}")


def _patch_retrieval(definition: AgentDefinition, iteration: int) -> tuple[AgentDefinition, str, str]:
    current = definition.retrieval
    if iteration % 2 == 1:
        updated = RetrievalConfig(
            chunk_size=current.chunk_size,
            chunk_overlap=current.chunk_overlap,
            top_k=current.top_k + 2,
            embedding_model=current.embedding_model,
        )
        what = f"Increased top_k from {current.top_k} to {updated.top_k}."
    else:
        updated = RetrievalConfig(
            chunk_size=current.chunk_size - 200,
            chunk_overlap=current.chunk_overlap,
            top_k=current.top_k,
            embedding_model=current.embedding_model,
        )
        what = f"Reduced chunk_size from {current.chunk_size} to {updated.chunk_size}."
    edited = definition.model_copy(update={"retrieval": updated})
    return edited, what, "The expected document text was not in the retrieved chunks."


def _prompt_defect_text(cases: list[EvalCase]) -> str:
    lines = [
        "PATCH prompt defect: When the context contains the fact, copy the fact's wording into the answer and cite the source file."
    ]
    for case in cases[:4]:
        lines.append(f"Missed question {case.id}: {case.question}")
    return "\n".join(lines)


def _refusal_text(cases: list[EvalCase]) -> str:
    lines = ["PATCH wrong refusal: Follow the expected behavior for these questions."]
    for case in cases[:4]:
        if case.expected_behavior == "refuse":
            lines.append(f"Refuse questions like {case.id}: {case.question}")
        else:
            lines.append(f"Do not refuse questions like {case.id}: {case.question}")
    return "\n".join(lines)


def _append(definition: AgentDefinition, addition: str, category: FailureCategory) -> tuple[AgentDefinition, str, str]:
    prompt = definition.system_prompt.rstrip() + "\n\n" + addition.strip() + "\n"
    why = {
        FailureCategory.prompt_defect: "The context contained the facts, but the answer did not use them.",
        FailureCategory.hallucination: "The answer or a citation went beyond the retrieved context.",
        FailureCategory.wrong_refusal: "The agent refused an answerable question or answered an out-of-scope one.",
    }[category]
    return definition.model_copy(update={"system_prompt": prompt}), addition.split("\n")[0], why
