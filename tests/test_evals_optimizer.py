import pytest

from forgeai.errors import GroqAPIError
from forgeai.evals.checks import grade_case, verdict_from_grade
from forgeai.evals.judge import judge_case
from forgeai.optimizer.classifier import dominant_category
from forgeai.optimizer.loop import run_optimizer
from forgeai.optimizer.patches import apply_patch
from forgeai.schemas import (
    AgentDefinition,
    AgentReply,
    CaseVerdict,
    Citation,
    CriterionResult,
    EvalCase,
    EvalCaseType,
    EvalSet,
    FailureCategory,
    RetrievedChunk,
    RetrievalConfig,
    Scorecard,
    TurnTrace,
)

FACT = "Annual leave is 24 days for shore staff."


def _case(*, behavior="answer", case_type=EvalCaseType.answerable, case_id="case-1"):
    return EvalCase(
        id=case_id,
        type=case_type,
        question="How much annual leave is available to shore staff?",
        expected_sources=["policy.txt"] if behavior == "answer" else [],
        expected_facts=[FACT] if behavior == "answer" else [],
        expected_behavior=behavior,
    )


def _trace(
    *,
    answer=FACT,
    refused=False,
    citations=True,
    retrieved=True,
):
    chunks = (
        [RetrievedChunk(source="policy.txt", text=FACT, chunk_id="policy.txt::0")]
        if retrieved
        else []
    )
    return TurnTrace(
        reply=AgentReply(
            answer=answer,
            refused=refused,
            refusal_reason="Not supported" if refused else None,
            citations=[Citation(source="policy.txt", quote=FACT)] if citations else [],
        ),
        retrieved=chunks,
    )


def _definition():
    return AgentDefinition(
        name="Policy assistant",
        system_prompt="Answer from provided context.",
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract={"answer": "string"},
        must_answer=["leave"],
        must_refuse=["medical"],
        collection_name="test",
        chroma_path="chroma",
        documents_dir="docs",
    )


def test_deterministic_grading_passes_grounded_answer_and_refusal():
    answer = grade_case(_case(), _trace())
    refusal = grade_case(
        _case(behavior="refuse", case_type=EvalCaseType.refusal),
        _trace(answer="I cannot provide private medical information.", refused=True, citations=False),
    )

    assert answer[0] is True
    assert answer[1] is None
    assert refusal[0] is True
    assert refusal[1] is None


@pytest.mark.parametrize(
    ("trace", "category"),
    [
        (_trace(citations=False), FailureCategory.prompt_defect),
        (_trace(retrieved=False), FailureCategory.retrieval_miss),
        (_trace(answer="Annual leave is 99 days for shore staff."), FailureCategory.hallucination),
    ],
)
def test_deterministic_grading_classifies_answer_failures(trace, category):
    passed, actual_category, reasons, criteria = grade_case(_case(), trace)

    assert passed is False
    assert actual_category == category
    assert reasons
    assert criteria


def test_deterministic_grading_flags_answer_when_refusal_is_required():
    passed, category, reasons, _ = grade_case(
        _case(behavior="refuse", case_type=EvalCaseType.refusal),
        _trace(answer="A private diagnosis is available.", refused=False),
    )

    assert passed is False
    assert category == FailureCategory.wrong_refusal
    assert any("should have been refused" in reason for reason in reasons)


class JudgeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete_json(self, *, system, user, model=None):
        self.calls += 1
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_llm_judge_runs_each_criterion_and_returns_aggregate():
    llm = JudgeLLM(
        [
            {"pass": True, "reason": "Grounded."},
            {"pass": True, "reason": "Facts match."},
            {"pass": True, "reason": "Behavior is correct."},
        ]
    )

    passed, criteria = judge_case(llm, _case(), _trace())

    assert passed is True
    assert llm.calls == 3
    assert [item.name for item in criteria] == ["grounded", "fact_match", "correct_refusal"]
    assert all(item.source == "judge" and item.passed for item in criteria)


def test_llm_judge_failure_is_reported_without_claiming_a_pass():
    passed, criteria = judge_case(
        JudgeLLM([GroqAPIError("offline")]),
        _case(),
        _trace(),
    )

    assert passed is None
    assert len(criteria) == 1
    assert criteria[0].passed is False
    assert "offline" in criteria[0].reason


def test_judge_disagreement_never_changes_official_deterministic_result():
    case = _case()
    deterministic, category, reasons, criteria = grade_case(case, _trace(citations=False))
    verdict = verdict_from_grade(
        case,
        deterministic,
        category,
        reasons,
        criteria,
        judge_pass=True,
        judge_criteria=[
            CriterionResult(name="judge", passed=True, reason="Judge accepted.", source="judge")
        ],
    )

    assert verdict.disagreement is True
    assert verdict.judge_pass is True
    assert verdict.official_pass is False


def test_targeted_patch_handles_each_failure_category():
    definition = _definition()
    cases = [_case()]
    patch_cases = [
        (FailureCategory.retrieval_miss, "top_k"),
        (FailureCategory.prompt_defect, "PATCH prompt defect"),
        (FailureCategory.hallucination, "PATCH hallucination"),
        (FailureCategory.wrong_refusal, "PATCH wrong refusal"),
    ]

    for category, expected in patch_cases:
        updated, changed, why = apply_patch(definition, category, cases, iteration=1)
        combined = f"{changed}\n{updated.system_prompt}\n{updated.retrieval.top_k}"
        assert expected in combined
        assert why
        assert updated is not definition


@pytest.mark.parametrize(
    "category",
    [
        FailureCategory.retrieval_miss,
        FailureCategory.prompt_defect,
        FailureCategory.hallucination,
        FailureCategory.wrong_refusal,
    ],
)
def test_optimizer_classifies_each_supported_failure_category(category):
    verdict = CaseVerdict(
        case_id="case-1",
        case_type=EvalCaseType.answerable,
        deterministic_pass=False,
        official_pass=False,
        failure_category=category,
    )

    assert dominant_category([verdict]) == category


def _scorecard(pass_count, total, categories):
    verdicts = []
    for index in range(total):
        passed = index < pass_count
        category = None if passed else categories[index - pass_count]
        verdicts.append(
            CaseVerdict(
                case_id=f"case-{index}",
                case_type=EvalCaseType.answerable,
                deterministic_pass=passed,
                official_pass=passed,
                failure_category=category,
                reasons=[] if passed else [category.value],
            )
        )
    return Scorecard(
        iteration=0,
        total=total,
        deterministic_passes=pass_count,
        judge_passes=None,
        judge_ran=0,
        disagreements=0,
        pass_rate=pass_count / total if total else 0,
        verdicts=verdicts,
    )


def _eval_set(total):
    return EvalSet(
        cases=[
            _case(case_id=f"case-{index}")
            for index in range(total)
        ]
    )


def test_optimizer_early_stops_when_a_targeted_patch_does_not_improve():
    cards = iter(
        [
            _scorecard(0, 1, [FailureCategory.retrieval_miss]),
            _scorecard(0, 1, [FailureCategory.retrieval_miss]),
            _scorecard(1, 1, []),
        ]
    )
    calls = []

    def evaluate(definition):
        calls.append(definition)
        return next(cards)

    _, scorecards, logs = run_optimizer(_definition(), _eval_set(1), evaluate)

    assert len(calls) == 2
    assert len(scorecards) == 2
    assert len(logs) == 1
    assert logs[0].score_after == 0
    assert logs[0].pass_after == 0


def test_optimizer_respects_three_evaluation_cap_and_logs_only_measured_patches():
    cards = iter(
        [
            _scorecard(0, 3, [FailureCategory.prompt_defect] * 3),
            _scorecard(1, 3, [FailureCategory.prompt_defect] * 2),
            _scorecard(2, 3, [FailureCategory.prompt_defect]),
        ]
    )
    calls = []

    def evaluate(definition):
        calls.append(definition)
        return next(cards)

    _, scorecards, logs = run_optimizer(_definition(), _eval_set(3), evaluate, max_iterations=12)

    assert len(calls) == 3
    assert len(scorecards) == 3
    assert len(logs) == 2
    assert logs[0].score_after == pytest.approx(1 / 3)
    assert logs[1].score_after == pytest.approx(2 / 3)
