"""Honest report. The pass rate is computed from the scorecard, never edited upward."""

from __future__ import annotations

from forgeai.schemas import AgentDefinition, EvalSet, IterationLog, RequirementsDocument, Scorecard


def render_report(
    requirements: RequirementsDocument,
    agent: AgentDefinition | None,
    eval_set: EvalSet | None,
    scorecards: list[Scorecard],
    iterations: list[IterationLog],
) -> str:
    lines = ["# ForgeAI quality report", ""]
    lines.append(f"Brief: {requirements.brief}")
    lines.append("")
    unsupported = [item for item in requirements.groundability if item.status == "unsupported"]
    if unsupported:
        lines.append("## Topics the documents do not support")
        lines.append("")
        for item in unsupported:
            lines.append(f"- {item.topic}: {item.reason}")
        lines.append("")
    if not requirements.proceed or agent is None:
        lines.append("## Factory stopped")
        lines.append("")
        lines.append(requirements.stop_reason or "No agent was generated.")
        lines.append("")
        lines.append("No evaluation score is claimed, because no agent was produced.")
        return "\n".join(lines)

    lines.append("## Agent")
    lines.append("")
    lines.append(f"- Name: {agent.name}")
    lines.append(f"- Tools: {', '.join(agent.tools) if agent.tools else '(none)'}")
    lines.append(
        f"- Retrieval: chunk_size {agent.retrieval.chunk_size}, "
        f"overlap {agent.retrieval.chunk_overlap}, top_k {agent.retrieval.top_k}"
    )
    lines.append(f"- Must answer: {', '.join(agent.must_answer) or '(none)'}")
    lines.append(f"- Must refuse: {', '.join(agent.must_refuse) or '(none)'}")
    lines.append("")

    if eval_set is not None:
        counts: dict[str, int] = {}
        for case in eval_set.cases:
            counts[case.type.value] = counts.get(case.type.value, 0) + 1
        mix = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        lines.append(f"Evaluation set: {len(eval_set.cases)} generated cases ({mix}).")
        for note in eval_set.notes:
            lines.append(note)
        lines.append("")

    if not scorecards:
        lines.append("No evaluation was run.")
        return "\n".join(lines)

    lines.append("## Scores by iteration")
    lines.append("")
    lines.append("The official result is the deterministic gate. The judge does not raise that number.")
    lines.append("")
    for card in scorecards:
        lines.append(
            f"- Iteration {card.iteration}: {card.deterministic_passes}/{card.total} "
            f"({card.pass_rate:.1%}) deterministic passes."
        )
        if card.judge_ran:
            lines.append(
                f"  Judge passes: {card.judge_passes}/{card.judge_ran}. "
                f"Disagreements with the deterministic gate: {card.disagreements}."
            )
        if card.by_category:
            breakdown = ", ".join(f"{name} {count}" for name, count in sorted(card.by_category.items()))
            lines.append(f"  Failure categories: {breakdown}.")
    lines.append("")

    if iterations:
        lines.append("## Changes")
        lines.append("")
        for item in iterations:
            after = "not re-measured" if item.score_after is None else f"{item.pass_after}/{item.total} ({item.score_after:.1%})"
            lines.append(
                f"- Iteration {item.iteration} targeted `{item.category.value}` "
                f"for cases {', '.join(item.case_ids) or '(none)'}."
            )
            lines.append(f"  What changed: {item.what_changed}")
            lines.append(f"  Why: {item.why}")
            lines.append(
                f"  Score before: {item.pass_before}/{item.total} ({item.score_before:.1%}). "
                f"Score after: {after}."
            )
        lines.append("")

    last = scorecards[-1]
    lines.append("## What still fails")
    lines.append("")
    remaining = [verdict for verdict in last.verdicts if not verdict.official_pass]
    if not remaining:
        lines.append(
            f"Every generated case passed the deterministic gates ({last.deterministic_passes}/{last.total}). "
            "That does not prove the agent is right on questions outside this set."
        )
    else:
        lines.append(
            f"{len(remaining)} of {last.total} cases still fail. "
            f"The official pass rate is {last.deterministic_passes}/{last.total} ({last.pass_rate:.1%})."
        )
        lines.append("")
        for verdict in remaining:
            category = verdict.failure_category.value if verdict.failure_category else "unclassified"
            reason = " ".join(verdict.reasons) or "No reason recorded."
            lines.append(f"- {verdict.case_id} ({category}): {reason}")
    if last.disagreements:
        lines.append("")
        lines.append(
            f"The judge disagreed with the deterministic gate on {last.disagreements} cases. "
            "Those cases keep the deterministic result."
        )
    lines.append("")
    return "\n".join(lines)
