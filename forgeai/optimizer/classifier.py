"""Pick the failure category the next patch should target."""

from __future__ import annotations

from collections import Counter

from forgeai.schemas import CaseVerdict, FailureCategory

# Retrieval is fixed first on a tie because the other patches cannot see text that was never retrieved.
PRIORITY = (
    FailureCategory.retrieval_miss,
    FailureCategory.wrong_refusal,
    FailureCategory.hallucination,
    FailureCategory.prompt_defect,
)


def dominant_category(verdicts: list[CaseVerdict]) -> FailureCategory | None:
    counts: Counter[FailureCategory] = Counter()
    for verdict in verdicts:
        if not verdict.official_pass and verdict.failure_category is not None:
            counts[verdict.failure_category] += 1
    if not counts:
        return None
    return max(counts, key=lambda category: (counts[category], -PRIORITY.index(category)))
