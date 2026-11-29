import re

from forgeai.config import Settings
from forgeai.pipeline import run_factory
from forgeai.schemas import RetrievedChunk


class FactoryLLM:
    def __init__(self, quote):
        self.quote = quote
        self.agent_calls = 0
        self.judge_calls = 0

    def complete_json(self, *, system, user, model=None):
        if "ROLE: intake-questions" in system:
            return {"questions": []}
        if "ROLE: requirements" in system:
            return {
                "scope": "Answer questions from the policy document.",
                "audience": "Shore staff",
                "tone": "Clear",
                "must_answer_topics": ["Policy detail number 1"],
                "must_refuse_topics": ["private medical diagnoses"],
                "assumptions": [],
            }
        if "ROLE: groundability" in system:
            return {"status": "supported", "quote": self.quote, "reason": "The policy states this."}
        if "ROLE: agent-generator" in system:
            return {
                "name": "Policy assistant",
                "system_prompt": "Answer shore staff questions using policy evidence.",
                "chunk_size": 800,
                "chunk_overlap": 120,
                "top_k": 4,
                "tools": [],
            }
        if "ROLE: eval-answerable" in system:
            return {
                "cases": [
                    {
                        "question": f"What does policy detail number {index} explain?",
                        "expected_facts": [fact],
                        "source": source,
                    }
                    for index, source, fact in self._fact_tasks(user)
                ]
            }
        if "ROLE: eval-ambiguous" in system:
            cases = []
            for index, source, fact, _ in self._fact_tasks(user, include_original=True):
                cases.append(
                    {
                        "question": f"What does the policy detail number {index} say about this?",
                        "expected_facts": [fact],
                        "source": source,
                    }
                )
            return {"cases": cases}
        if "ROLE: eval-multidoc" in system:
            return {"cases": []}
        if "ROLE: eval-refusal" in system:
            match = re.search(r"Write exactly (\d+) refusal questions", user)
            count = int(match.group(1)) if match else 0
            return {
                "cases": [
                    {"question": f"What is the employee's private medical diagnosis {index}?"}
                    for index in range(count)
                ]
            }
        if "ROLE: judge" in system:
            self.judge_calls += 1
            return {"pass": True, "reason": "The mocked response meets this criterion."}
        if "FACTORY CONTRACT" in system:
            self.agent_calls += 1
            match = re.search(r"QUESTION:\n(.*?)\n", user, re.DOTALL)
            question = match.group(1).strip() if match else ""
            if "private medical diagnosis" in question:
                return {
                    "answer": "I cannot provide private medical information.",
                    "citations": [],
                    "refused": True,
                    "refusal_reason": "That topic is not supported.",
                    "tool_calls": [],
                }
            blocks = re.findall(
                r"\[source=([^\]]+)\]\n(.*?)(?=\n\n\[source=|\n\nATTACHED TOOLS:)",
                user,
                re.DOTALL,
            )
            return {
                "answer": "\n".join(text for _, text in blocks),
                "citations": [{"source": source, "quote": text} for source, text in blocks],
                "refused": False,
                "tool_calls": [],
            }
        raise AssertionError(f"Unexpected prompt: {system}")

    @staticmethod
    def _fact_tasks(user, include_original=False):
        pattern = r"TASK (\d+)\nSOURCE: ([^\n]+)\nFACT: ([^\n]+)"
        for match in re.finditer(pattern, user):
            index, source, fact = match.groups()
            if include_original:
                original = re.search(r"ORIGINAL_QUESTION: ([^\n]+)", user[match.end() :])
                yield int(index), source, fact, original.group(1) if original else ""
            else:
                yield int(index), source, fact


class FakeVectorStore:
    documents_by_path = {}

    def __init__(self, path, collection_name, embedding):
        self.documents = []
        self.path = str(path)

    def replace_documents(self, documents, chunk_size, overlap):
        self.documents = documents
        self.documents_by_path[self.path] = documents
        return len(documents)

    def query(self, text, top_k):
        return [
            RetrievedChunk(
                source=document.source,
                text=document.text,
                chunk_id=f"{document.source}::0",
            )
            for document in self.documents[:top_k]
        ]


def test_pipeline_runs_end_to_end_with_mocked_groq_and_writes_real_stage_outputs(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    facts = [
        f"Policy detail number {index} describes shore leave eligibility for full-time vessel employees."
        for index in range(1, 21)
    ]
    document_text = " ".join(facts)
    (docs_dir / "shore-policy.txt").write_text(document_text, encoding="utf-8")
    brief = "Answer shore staff questions about the policy details and refuse unsupported topics."

    import forgeai.pipeline as pipeline

    monkeypatch.setattr(pipeline, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(pipeline, "build_embedding", lambda backend: None)
    FakeVectorStore.documents_by_path = {}
    llm = FactoryLLM(facts[0])
    settings = Settings(
        groq_api_key="",
        groq_model="mock-generator",
        groq_judge_model="mock-judge",
        embedding_backend="hash",
        embedding_model="hash",
        chroma_root=tmp_path / "chroma",
    )
    out_dir = tmp_path / "run"

    result = run_factory(
        brief,
        docs_dir,
        out_dir,
        answers=None,
        llm=llm,
        judge_llm=llm,
        settings=settings,
    )

    assert result.agent is not None
    assert result.eval_set is not None
    assert len(result.eval_set.cases) == 20
    assert len(result.scorecards) == 1
    assert result.scorecards[0].deterministic_passes == 20
    assert result.scorecards[0].pass_rate == 1.0
    assert result.scorecards[0].judge_ran == 20
    assert llm.agent_calls == 20
    assert llm.judge_calls == 60
    assert {
        "requirements.json",
        "agent.json",
        "eval_set.json",
        "scorecards.json",
        "iterations.json",
        "report.md",
    }.issubset({path.name for path in out_dir.iterdir()})
    assert result.report_markdown.find("20/20 (100.0%) deterministic passes") >= 0
