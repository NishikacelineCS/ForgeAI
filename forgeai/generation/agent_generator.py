"""Build the declarative agent definition. Tools are filtered after the model proposes them."""

from __future__ import annotations

from forgeai.errors import GroundabilityStop, MalformedLLMResponse
from forgeai.generation.prompt_loader import load_prompt
from forgeai.llm.parsing import expect_object
from forgeai.schemas import AgentDefinition, LoadedDocument, RequirementsDocument, RetrievalConfig
from forgeai.tools.registry import allowed_tools, filter_tools, tool_catalog

OUTPUT_CONTRACT = {
    "answer": "string",
    "citations": "list of objects with source and quote",
    "refused": "boolean",
    "refusal_reason": "string or null",
}


def generate_agent(
    llm,
    requirements: RequirementsDocument,
    documents: list[LoadedDocument],
    *,
    collection_name: str,
    chroma_path: str,
    documents_dir: str,
) -> AgentDefinition:
    if not requirements.proceed:
        raise GroundabilityStop(requirements.stop_reason or "The brief is not groundable.")
    justified = allowed_tools(requirements.brief, requirements, documents)
    data = expect_object(
        llm.complete_json(
            system=load_prompt("agent_generator.md"),
            user=_user_message(requirements, justified),
        ),
        "Agent definition",
    )
    proposed = data.get("tools", [])
    if not isinstance(proposed, list):
        raise MalformedLLMResponse("tools must be a list.")
    tools = filter_tools([str(name) for name in proposed], justified)
    retrieval = RetrievalConfig(
        chunk_size=_as_int(data.get("chunk_size"), 800),
        chunk_overlap=_as_int(data.get("chunk_overlap"), 120),
        top_k=_as_int(data.get("top_k"), 4),
    )
    base_prompt = str(data.get("system_prompt", "")).strip()
    if not base_prompt:
        raise MalformedLLMResponse("The agent generator returned an empty system prompt.")
    name = str(data.get("name", "")).strip() or "Document agent"
    return AgentDefinition(
        name=name,
        system_prompt=seal_system_prompt(base_prompt, requirements, tools),
        retrieval=retrieval,
        tools=tools,
        output_contract=OUTPUT_CONTRACT,
        must_answer=list(requirements.must_answer_topics),
        must_refuse=list(requirements.must_refuse_topics),
        collection_name=collection_name,
        chroma_path=chroma_path,
        documents_dir=documents_dir,
    )


def seal_system_prompt(base_prompt: str, requirements: RequirementsDocument, tools: list[str]) -> str:
    """Append the contract. Later patches append more lines. They do not replace this prompt."""
    answer = ", ".join(requirements.must_answer_topics) or "(none)"
    refuse = ", ".join(requirements.must_refuse_topics) or "(none)"
    tool_line = ", ".join(tools) if tools else "(none)"
    return (
        f"{base_prompt.rstrip()}\n\n"
        "FACTORY CONTRACT\n"
        f"Audience: {requirements.audience}\n"
        f"Tone: {requirements.tone}\n"
        f"Answer only these topics: {answer}\n"
        f"Refuse these topics: {refuse}\n"
        f"Attached tools: {tool_line}\n"
        "Use only the retrieved context and attached tool results.\n"
        "If the answer is not there, set refused to true and explain what is missing.\n"
        "For a factual answer, copy a quote of at least 12 characters into citations.\n"
        "The quote must appear in the context. Do not invent numbers, prices, or policy rules.\n"
        "Respond as JSON with keys answer, citations, refused, refusal_reason, tool_calls.\n"
        'citations is a list of {"source": "filename", "quote": "verbatim span"}.\n'
        'tool_calls is a list of {"name": "tool", "arguments": {}}. Use [] when no tool is needed.\n'
    )


def _user_message(requirements: RequirementsDocument, justified: list[str]) -> str:
    catalog = "\n".join(f"- {item['name']}: {item['description']}" for item in tool_catalog())
    allowed = ", ".join(justified) if justified else "(none)"
    return (
        f"BRIEF:\n{requirements.brief}\n\n"
        f"SCOPE:\n{requirements.scope}\n\n"
        f"AUDIENCE: {requirements.audience}\nTONE: {requirements.tone}\n"
        f"MUST ANSWER: {requirements.must_answer_topics}\n"
        f"MUST REFUSE: {requirements.must_refuse_topics}\n"
        f"ASSUMPTIONS: {requirements.assumptions}\n\n"
        f"TOOL CATALOG:\n{catalog}\n\n"
        f"TOOLS YOU MAY PROPOSE: {allowed}"
    )


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
