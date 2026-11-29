import re

import pytest

from forgeai.errors import ForgeAIError
from forgeai.evals.generator import EvalQuota, generate_eval_set
from forgeai.schemas import EvalCaseType, LoadedDocument, RequirementsDocument


class GeneratedCaseLLM:
    def __init__(
        self,
        *,
        invalidate_answerable_once=False,
        invalidate_ambiguous_once=False,
        invalidate_refusal_once=False,
    ):
        self.answerable_calls = 0
        self.ambiguous_calls = 0
        self.invalidate_answerable_once = invalidate_answerable_once
        self.invalidate_ambiguous_once = invalidate_ambiguous_once
        self.invalidate_refusal_once = invalidate_refusal_once
        self.refusal_calls = 0

    def complete_json(self, *, system, user, model=None):
        if "ROLE: eval-answerable" in system:
            self.answerable_calls += 1
            cases = []
            for index, source, fact in self._fact_tasks(user):
                result_source = source
                if self.invalidate_answerable_once and self.answerable_calls == 1:
                    result_source = "not-the-source.txt"
                cases.append(
                    {
                        "question": f"What does policy detail number {index} in {source} explain?",
                        "expected_facts": [fact],
                        "source": result_source,
                    }
                )
            return {"cases": cases}
        if "ROLE: eval-ambiguous" in system:
            self.ambiguous_calls += 1
            cases = []
            for index, source, fact, original in self._fact_tasks(user, include_original=True):
                question = original
                if not self.invalidate_ambiguous_once or self.ambiguous_calls > 1:
                    question = f"What does the {source} policy detail number {index} say about this?"
                cases.append(
                    {
                        "question": question,
                        "expected_facts": [fact],
                        "source": source,
                    }
                )
            return {"cases": cases}
        if "ROLE: eval-multidoc" in system:
            cases = []
            for index, match in enumerate(
                re.finditer(
                    r"TASK \d+\nSOURCE_A: ([^\n]+)\nFACT_A: ([^\n]+)\n"
                    r"SOURCE_B: ([^\n]+)\nFACT_B: ([^\n]+)",
                    user,
                ),
                start=1,
            ):
                source_a, fact_a, source_b, fact_b = match.groups()
                cases.append(
                    {
                        "question": f"How do the two policy sources connect for case {index}?",
                        "expected_facts": [fact_a, fact_b],
                        "sources": [source_a, source_b],
                    }
                )
            return {"cases": cases}
        if "ROLE: eval-refusal" in system:
            self.refusal_calls += 1
            match = re.search(r"Write exactly (\d+) refusal questions", user)
            count = int(match.group(1)) if match else 0
            if self.invalidate_refusal_once and self.refusal_calls == 1 and count:
                return {
                    "cases": [
                        {
                            "question": "Policy detail number 1 at policy describes shore leave eligibility for full-time vessel employees?"
                        }
                    ]
                }
            return {
                "cases": [
                    {"question": f"What is the employee's private medical diagnosis {index}?"}
                    for index in range(count)
                ]
            }
        raise AssertionError(f"Unexpected prompt: {system}")

    @staticmethod
    def _fact_tasks(user, include_original=False):
        pattern = r"TASK (\d+)\nSOURCE: ([^\n]+)\nFACT: ([^\n]+)"
        for match in re.finditer(pattern, user):
            index, source, fact = match.groups()
            if include_original:
                following = user[match.end() :]
                question = re.search(r"ORIGINAL_QUESTION: ([^\n]+)", following)
                yield int(index), source, fact, question.group(1) if question else ""
            else:
                yield int(index), source, fact


def _requirements():
    return RequirementsDocument(
        brief="Answer questions from the supplied policies.",
        scope="Policy questions",
        audience="Employees",
        tone="Clear",
        must_answer_topics=["policy details"],
        must_refuse_topics=["private medical information"],
        document_inventory=[],
    )


def _documents(counts):
    documents = []
    for source, count in counts.items():
        facts = [
            f"Policy detail number {index} at {source.removesuffix('.txt')} describes shore leave eligibility for full-time vessel employees."
            for index in range(1, count + 1)
        ]
        documents.append(LoadedDocument(source=source, kind="txt", text=" ".join(facts)))
    return documents


def test_single_document_reassigns_multi_doc_quota_and_generates_twenty():
    cases = generate_eval_set(
        GeneratedCaseLLM(),
        _documents({"single-policy.txt": 20}),
        _requirements(),
    )

    counts = {case_type: sum(case.type == case_type for case in cases.cases) for case_type in EvalCaseType}
    assert len(cases.cases) == 20
    assert counts[EvalCaseType.answerable] == 14
    assert counts[EvalCaseType.refusal] == 4
    assert counts[EvalCaseType.ambiguous] == 2
    assert counts[EvalCaseType.multi_doc] == 0
    assert any("reassigned" in note for note in cases.notes)


def test_multi_document_generation_uses_cross_source_facts():
    cases = generate_eval_set(
        GeneratedCaseLLM(),
        _documents({"policy-a.txt": 12, "policy-b.txt": 12, "policy-c.txt": 12}),
        _requirements(),
    )

    multi = [case for case in cases.cases if case.type == EvalCaseType.multi_doc]
    assert len(cases.cases) == 20
    assert len(multi) == 2
    assert all(len(set(case.expected_sources)) == 2 for case in multi)
    assert all(len(set(case.expected_facts)) == 2 for case in multi)
    assert {source for case in multi for source in case.expected_sources} == {
        "policy-a.txt",
        "policy-b.txt",
        "policy-c.txt",
    }


def test_invalid_answerable_and_ambiguous_cases_are_retried():
    llm = GeneratedCaseLLM(
        invalidate_answerable_once=True,
        invalidate_ambiguous_once=True,
    )
    cases = generate_eval_set(
        llm,
        _documents({"policy.txt": 2}),
        _requirements(),
        EvalQuota(answerable=1, refusal=0, ambiguous=1, multi_doc=0),
    )

    assert len(cases.cases) == 2
    assert llm.answerable_calls == 2
    assert llm.ambiguous_calls == 2
    answerable = next(case for case in cases.cases if case.type == EvalCaseType.answerable)
    ambiguous = next(case for case in cases.cases if case.type == EvalCaseType.ambiguous)
    assert answerable.expected_sources == ["policy.txt"]
    assert ambiguous.question != answerable.question
    assert ambiguous.expected_facts == answerable.expected_facts


def test_refusal_generator_retries_a_question_answered_by_the_documents():
    llm = GeneratedCaseLLM(invalidate_refusal_once=True)
    cases = generate_eval_set(
        llm,
        _documents({"policy.txt": 2}),
        _requirements(),
        EvalQuota(answerable=1, refusal=1, ambiguous=0, multi_doc=0),
    )

    refusal = next(case for case in cases.cases if case.type == EvalCaseType.refusal)
    assert llm.refusal_calls == 2
    assert "private medical diagnosis" in refusal.question


def test_eval_generation_fails_instead_of_fabricating_when_documents_are_too_short():
    with pytest.raises(ForgeAIError, match="usable factual sentences"):
        generate_eval_set(
            GeneratedCaseLLM(),
            _documents({"short.txt": 1}),
            _requirements(),
            EvalQuota(answerable=2, refusal=0, ambiguous=0, multi_doc=0),
        )


def test_multi_document_case_requires_distinct_facts_from_each_source():
    duplicate_fact = "Policy detail number 1 describes shore leave eligibility for full-time vessel employees."
    documents = [
        LoadedDocument(source="policy-a.txt", kind="txt", text=duplicate_fact),
        LoadedDocument(source="policy-b.txt", kind="txt", text=duplicate_fact),
    ]

    with pytest.raises(ForgeAIError, match="multi-document 0"):
        generate_eval_set(
            GeneratedCaseLLM(),
            documents,
            _requirements(),
            EvalQuota(answerable=1, refusal=0, ambiguous=0, multi_doc=1),
        )
