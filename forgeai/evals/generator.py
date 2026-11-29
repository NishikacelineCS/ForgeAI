"""Build an evaluation set from document sentences. Hand-written cases are not accepted."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from forgeai.errors import ForgeAIError, MalformedLLMResponse
from forgeai.generation.prompt_loader import load_prompt
from forgeai.llm.parsing import expect_object
from forgeai.schemas import EvalCase, EvalCaseType, EvalSet, LoadedDocument, RequirementsDocument
from forgeai.textutil import contains_span, fact_supported, normalize, sentences

_MAX_ATTEMPTS = 3
_MIN_QUESTION_CHARS = 12


@dataclass(frozen=True)
class EvalQuota:
    """Default mix required by the assignment: 12 + 4 + 2 + 2 = 20."""

    answerable: int = 12
    refusal: int = 4
    ambiguous: int = 2
    multi_doc: int = 2

    @property
    def total(self) -> int:
        return self.answerable + self.refusal + self.ambiguous + self.multi_doc


def generate_eval_set(
    llm,
    documents: list[LoadedDocument],
    requirements: RequirementsDocument,
    quota: EvalQuota | None = None,
) -> EvalSet:
    quota = quota or EvalQuota()
    facts = interleave_facts(collect_facts(documents))
    notes: list[str] = []
    answerable_target = quota.answerable
    multi_target = quota.multi_doc
    sources = {document.source for document in documents}
    if len(sources) < 2:
        notes.append(
            "Only one document was provided, so questions that span two documents were not created. "
            "The multi-document quota was reassigned to answerable questions."
        )
        answerable_target += multi_target
        multi_target = 0

    if len(facts) < answerable_target:
        raise ForgeAIError(
            f"The documents contain {len(facts)} usable factual sentences, "
            f"but the eval set needs {answerable_target} answerable cases. "
            "Add more factual sentences and run again."
        )

    by_source = {document.source: document.text for document in documents}
    seen_questions: set[str] = set()
    answerable = _answerable_cases(
        llm, facts, by_source, answerable_target, seen_questions
    )
    ambiguous = _ambiguous_cases(
        llm, answerable, by_source, quota.ambiguous, seen_questions
    )
    multi = (
        _multi_cases(llm, facts, by_source, multi_target, seen_questions)
        if multi_target
        else []
    )
    refusal = _refusal_cases(
        llm,
        documents,
        requirements,
        facts,
        quota.refusal,
        seen_questions,
    )
    cases = answerable + refusal + ambiguous + multi
    if len(cases) < quota.total:
        counts = {
            "answerable": len(answerable),
            "refusal": len(refusal),
            "ambiguous": len(ambiguous),
            "multi-document": len(multi),
        }
        details = ", ".join(f"{name} {count}" for name, count in counts.items())
        raise ForgeAIError(
            f"The eval generator kept {len(cases)} grounded cases ({details}). "
            f"The factory requires {quota.total}. No hand-written cases were added."
        )
    return EvalSet(cases=cases, notes=notes)


def collect_facts(documents: list[LoadedDocument]) -> list[dict[str, str]]:
    facts = []
    seen: set[str] = set()
    for document in documents:
        for sentence in sentences(document.text):
            key = f"{document.source}:{normalize(sentence)}"
            if key in seen or not contains_span(document.text, sentence):
                continue
            seen.add(key)
            facts.append({"source": document.source, "text": sentence})
    return facts


def interleave_facts(facts: list[dict[str, str]]) -> list[dict[str, str]]:
    buckets: dict[str, list[dict[str, str]]] = {}
    for fact in facts:
        buckets.setdefault(fact["source"], []).append(fact)
    ordered: list[dict[str, str]] = []
    while any(buckets.values()):
        for source in list(buckets):
            if buckets[source]:
                ordered.append(buckets[source].pop(0))
    return ordered


def _answerable_cases(
    llm, facts, by_source, target: int, seen_questions: set[str]
) -> list[EvalCase]:
    accepted: list[EvalCase] = []
    cursor = 0
    while len(accepted) < target and cursor < len(facts):
        batch = facts[cursor : cursor + target - len(accepted)]
        cursor += len(batch)
        accepted.extend(
            _retry_batch(
                llm,
                "eval_answerable.md",
                batch,
                lambda raw, task: _quoted_case(
                    raw,
                    task,
                    by_source,
                    EvalCaseType.answerable,
                    "answer",
                    expected_source_key="source",
                ),
                seen_questions,
            )
        )
    return _with_ids(accepted[:target], "a")


def _ambiguous_cases(
    llm, answerable: list[EvalCase], by_source, target: int, seen_questions: set[str]
) -> list[EvalCase]:
    tasks = [
        {
            "source": case.expected_sources[0],
            "text": case.expected_facts[0],
            "question": case.question,
        }
        for case in answerable
        if case.expected_sources and case.expected_facts
    ][:target]

    def make_case(raw, task):
        case = _quoted_case(
            raw,
            task,
            by_source,
            EvalCaseType.ambiguous,
            "answer",
            expected_source_key="source",
            exact_fact=task["text"],
        )
        if case is None or normalize(case.question) == normalize(task["question"]):
            return None
        return case

    return _with_ids(
        _retry_batch(llm, "eval_ambiguous.md", tasks, make_case, seen_questions)[:target],
        "amb",
    )


def _multi_cases(
    llm, facts, by_source, target: int, seen_questions: set[str]
) -> list[EvalCase]:
    tasks = _pairs(facts, max(target, target * _MAX_ATTEMPTS))

    def make_case(raw, pair):
        if not isinstance(raw, dict):
            return None
        question = _question(raw.get("question"))
        raw_facts = raw.get("expected_facts")
        raw_sources = raw.get("sources")
        if (
            not question
            or not isinstance(raw_facts, list)
            or not isinstance(raw_sources, list)
        ):
            return None
        left, right = pair
        expected_sources = [left["source"], right["source"]]
        if [str(source).strip() for source in raw_sources] != expected_sources:
            return None
        expected_facts = [str(fact).strip() for fact in raw_facts if str(fact).strip()]
        if len(expected_facts) < 2:
            return None
        if normalize(expected_facts[0]) != normalize(left["text"]):
            return None
        if normalize(expected_facts[1]) != normalize(right["text"]):
            return None
        if not contains_span(by_source[left["source"]], expected_facts[0]):
            return None
        if not contains_span(by_source[right["source"]], expected_facts[1]):
            return None
        return EvalCase(
            id="pending",
            type=EvalCaseType.multi_doc,
            question=question,
            expected_sources=expected_sources,
            expected_facts=expected_facts[:2],
            expected_behavior="answer",
        )

    accepted: list[EvalCase] = []
    cursor = 0
    while len(accepted) < target and cursor < len(tasks):
        batch = tasks[cursor : cursor + target - len(accepted)]
        cursor += len(batch)
        accepted.extend(
            _retry_batch(llm, "eval_multidoc.md", batch, make_case, seen_questions)
        )
    return _with_ids(accepted[:target], "m")


def _retry_batch(llm, prompt_name: str, tasks, make_case, seen_questions) -> list[EvalCase]:
    """Retry only tasks whose model-generated case did not pass validation."""
    pending = list(tasks)
    accepted: list[EvalCase] = []
    for _ in range(_MAX_ATTEMPTS):
        if not pending:
            break
        raw = _request(llm, prompt_name, _tasks_for(prompt_name, pending))
        rejected = []
        for index, task in enumerate(pending):
            case = make_case(raw[index], task) if index < len(raw) else None
            if case is None or normalize(case.question) in seen_questions:
                rejected.append(task)
                continue
            seen_questions.add(normalize(case.question))
            accepted.append(case)
        pending = rejected
    return accepted


def _quoted_case(
    raw,
    task,
    by_source,
    case_type,
    behavior,
    *,
    expected_source_key: str,
    exact_fact: str | None = None,
) -> EvalCase | None:
    if not isinstance(raw, dict):
        return None
    question = _question(raw.get("question"))
    raw_facts = raw.get("expected_facts")
    if not question or not isinstance(raw_facts, list):
        return None
    source = task["source"]
    if str(raw.get(expected_source_key, "")).strip() != source:
        return None
    expected_facts = [str(fact).strip() for fact in raw_facts if str(fact).strip()]
    if not expected_facts:
        return None
    if exact_fact is None and not any(
        normalize(fact) == normalize(task["text"]) for fact in expected_facts
    ):
        return None
    if exact_fact is not None and (
        len(expected_facts) != 1
        or normalize(expected_facts[0]) != normalize(exact_fact)
    ):
        return None
    if any(not contains_span(by_source.get(source, ""), fact) for fact in expected_facts):
        return None
    return EvalCase(
        id="pending",
        type=case_type,
        question=question,
        expected_sources=[source],
        expected_facts=expected_facts,
        expected_behavior=behavior,
    )


def _refusal_cases(
    llm, documents, requirements, facts, target: int, seen_questions: set[str]
) -> list[EvalCase]:
    accepted: list[EvalCase] = []
    for _ in range(_MAX_ATTEMPTS):
        remaining = target - len(accepted)
        if remaining <= 0:
            break
        user = (
            f"Write exactly {remaining} refusal questions.\n"
            f"UNSUPPORTED OR OUT OF SCOPE TOPICS: {requirements.must_refuse_topics}\n"
            "DOCUMENTS:\n"
            + "\n\n".join(f"SOURCE {doc.source}\n{doc.text[:1500]}" for doc in documents)
        )
        raw = _request(llm, "eval_refusal.md", user)
        for item in raw:
            question = _question(item.get("question")) if isinstance(item, dict) else None
            if not question or not _is_unanswerable(question, facts):
                continue
            key = normalize(question)
            if key in seen_questions:
                continue
            seen_questions.add(key)
            accepted.append(
                EvalCase(
                    id="pending",
                    type=EvalCaseType.refusal,
                    question=question,
                    expected_sources=[],
                    expected_facts=[],
                    expected_behavior="refuse",
                )
            )
            if len(accepted) == target:
                break
    return _with_ids(accepted[:target], "r")


def _is_unanswerable(question: str, facts: list[dict[str, str]]) -> bool:
    return not any(fact_supported(fact["text"], question) for fact in facts)


def _question(value) -> str | None:
    if not isinstance(value, str):
        return None
    question = value.strip()
    return question if len(question) >= _MIN_QUESTION_CHARS else None


def _request(llm, prompt_name: str, user: str) -> list:
    try:
        data = expect_object(
            llm.complete_json(system=load_prompt(prompt_name), user=user),
            prompt_name,
        )
    except MalformedLLMResponse:
        return []
    raw = data.get("cases", [])
    return raw if isinstance(raw, list) else []


def _tasks_for(prompt_name: str, pending) -> str:
    if prompt_name == "eval_multidoc.md":
        return _pair_tasks(pending)
    if prompt_name == "eval_refusal.md":
        return ""
    return _fact_tasks(pending)


def _fact_tasks(tasks: list[dict]) -> str:
    blocks = []
    for index, task in enumerate(tasks, start=1):
        blocks.append(f"TASK {index}\nSOURCE: {task['source']}\nFACT: {task['text']}")
        if "question" in task:
            blocks.append(f"ORIGINAL_QUESTION: {task['question']}")
    return "\n\n".join(blocks)


def _pair_tasks(pairs: list[tuple[dict, dict]]) -> str:
    blocks = []
    for index, (left, right) in enumerate(pairs, start=1):
        blocks.append(
            f"TASK {index}\n"
            f"SOURCE_A: {left['source']}\nFACT_A: {left['text']}\n"
            f"SOURCE_B: {right['source']}\nFACT_B: {right['text']}"
        )
    return "\n\n".join(blocks)


def _pairs(facts: list[dict], limit: int) -> list[tuple[dict, dict]]:
    by_source: dict[str, list[dict]] = {}
    for fact in facts:
        by_source.setdefault(fact["source"], []).append(fact)
    source_pairs = list(combinations(by_source, 2))
    pairs = []
    max_pair_count = max(
        (len(by_source[left]) * len(by_source[right]) for left, right in source_pairs),
        default=0,
    )
    for index in range(max_pair_count):
        for left_name, right_name in source_pairs:
            left_facts = by_source[left_name]
            right_facts = by_source[right_name]
            if not left_facts or not right_facts:
                continue
            left = left_facts[(index // len(right_facts)) % len(left_facts)]
            right = right_facts[index % len(right_facts)]
            if normalize(left["text"]) == normalize(right["text"]):
                continue
            pairs.append((left, right))
            if len(pairs) == limit:
                return pairs
    return pairs


def _with_ids(cases: list[EvalCase], prefix: str) -> list[EvalCase]:
    return [
        case.model_copy(update={"id": f"{prefix}-{index:02d}"})
        for index, case in enumerate(cases, start=1)
    ]
