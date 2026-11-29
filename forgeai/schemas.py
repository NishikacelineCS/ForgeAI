"""Pydantic schemas for every artifact the factory writes."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FailureCategory(str, Enum):
    retrieval_miss = "retrieval_miss"
    prompt_defect = "prompt_defect"
    hallucination = "hallucination"
    wrong_refusal = "wrong_refusal"


class EvalCaseType(str, Enum):
    answerable = "answerable"
    refusal = "refusal"
    ambiguous = "ambiguous"
    multi_doc = "multi_doc"


class DocumentInventoryItem(BaseModel):
    source: str
    kind: str
    chars: int
    excerpt: str


class LoadedDocument(BaseModel):
    source: str
    kind: str
    text: str


class ClarifyingExchange(BaseModel):
    question: str
    answer: str


class GroundabilityTopic(BaseModel):
    topic: str
    status: Literal["supported", "unsupported"]
    quote: str | None = None
    source: str | None = None
    reason: str


class RequirementsDocument(BaseModel):
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    document_inventory: list[DocumentInventoryItem]
    assumptions: list[str] = Field(default_factory=list)
    clarifying_qa: list[ClarifyingExchange] = Field(default_factory=list)
    groundability: list[GroundabilityTopic] = Field(default_factory=list)
    proceed: bool = True
    stop_reason: str | None = None

    @field_validator("clarifying_qa")
    @classmethod
    def cap_questions(cls, value: list[ClarifyingExchange]) -> list[ClarifyingExchange]:
        if len(value) > 5:
            raise ValueError("At most 5 clarifying questions are allowed.")
        return value


class RetrievalConfig(BaseModel):
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    embedding_model: str = "all-MiniLM-L6-v2"

    @field_validator("chunk_size")
    @classmethod
    def chunk_bounds(cls, value: int) -> int:
        return max(200, min(value, 2000))

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_bounds(cls, value: int) -> int:
        return max(0, min(value, 400))

    @field_validator("top_k")
    @classmethod
    def top_k_bounds(cls, value: int) -> int:
        return max(1, min(value, 12))


class Citation(BaseModel):
    source: str
    quote: str


class AgentDefinition(BaseModel):
    name: str
    system_prompt: str
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)
    output_contract: dict[str, str]
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    collection_name: str
    chroma_path: str
    documents_dir: str


class EvalCase(BaseModel):
    id: str
    type: EvalCaseType
    question: str
    expected_sources: list[str]
    expected_facts: list[str] = Field(default_factory=list)
    expected_behavior: Literal["answer", "refuse"]


class EvalSet(BaseModel):
    cases: list[EvalCase]
    notes: list[str] = Field(default_factory=list)


class AgentReply(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None


class RetrievedChunk(BaseModel):
    source: str
    text: str
    chunk_id: str


class ToolResult(BaseModel):
    name: str
    arguments: dict
    output: str


class TurnTrace(BaseModel):
    reply: AgentReply
    retrieved: list[RetrievedChunk]
    tool_results: list[ToolResult] = Field(default_factory=list)


class CriterionResult(BaseModel):
    name: str
    passed: bool
    reason: str
    source: Literal["deterministic", "judge"]


class CaseVerdict(BaseModel):
    case_id: str
    case_type: EvalCaseType
    deterministic_pass: bool
    judge_pass: bool | None = None
    official_pass: bool
    disagreement: bool = False
    failure_category: FailureCategory | None = None
    reasons: list[str] = Field(default_factory=list)
    criteria: list[CriterionResult] = Field(default_factory=list)


class IterationLog(BaseModel):
    iteration: int
    category: FailureCategory
    what_changed: str
    why: str
    case_ids: list[str]
    score_before: float
    score_after: float | None = None
    pass_before: int
    pass_after: int | None = None
    total: int


class Scorecard(BaseModel):
    iteration: int
    total: int
    deterministic_passes: int
    judge_passes: int | None = None
    judge_ran: int = 0
    disagreements: int = 0
    pass_rate: float
    by_category: dict[str, int] = Field(default_factory=dict)
    verdicts: list[CaseVerdict] = Field(default_factory=list)


class FactoryRunResult(BaseModel):
    requirements: RequirementsDocument
    agent: AgentDefinition | None = None
    eval_set: EvalSet | None = None
    iterations: list[IterationLog] = Field(default_factory=list)
    scorecards: list[Scorecard] = Field(default_factory=list)
    report_markdown: str = ""
