"""Critic–optimizer loop. At most three evaluations, and it stops when a patch does not help."""

from __future__ import annotations

from collections.abc import Callable

from forgeai.optimizer.classifier import dominant_category
from forgeai.optimizer.patches import apply_patch
from forgeai.schemas import AgentDefinition, EvalSet, IterationLog, Scorecard

Evaluate = Callable[[AgentDefinition], Scorecard]
MAX_ITERATIONS = 3


def run_optimizer(
    definition: AgentDefinition,
    eval_set: EvalSet,
    evaluate_fn: Evaluate,
    max_iterations: int = 3,
) -> tuple[AgentDefinition, list[Scorecard], list[IterationLog]]:
    max_iterations = max(0, min(max_iterations, MAX_ITERATIONS))
    by_id = {case.id: case for case in eval_set.cases}
    current = definition
    cards: list[Scorecard] = []
    logs: list[IterationLog] = []
    pending: IterationLog | None = None
    previous_passes: int | None = None

    for iteration in range(1, max_iterations + 1):
        card = evaluate_fn(current).model_copy(update={"iteration": iteration})
        cards.append(card)
        if pending is not None:
            pending = pending.model_copy(
                update={
                    "score_after": card.pass_rate,
                    "pass_after": card.deterministic_passes,
                }
            )
            logs.append(pending)
            pending = None
            if previous_passes is not None and card.deterministic_passes <= previous_passes:
                break
        if card.total == 0 or card.deterministic_passes == card.total or iteration == max_iterations:
            break
        category = dominant_category(card.verdicts)
        if category is None:
            break
        failed = [
            by_id[verdict.case_id]
            for verdict in card.verdicts
            if verdict.failure_category == category and verdict.case_id in by_id
        ]
        current, what, why = apply_patch(current, category, failed, iteration)
        pending = IterationLog(
            iteration=iteration,
            category=category,
            what_changed=what,
            why=why,
            case_ids=[case.id for case in failed],
            score_before=card.pass_rate,
            pass_before=card.deterministic_passes,
            total=card.total,
        )
        previous_passes = card.deterministic_passes
    return current, cards, logs
