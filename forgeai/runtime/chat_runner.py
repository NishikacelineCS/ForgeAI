"""Generic chat runner. It loads a definition and does not know which demo produced it."""

from __future__ import annotations

from pathlib import Path

from forgeai.errors import AgentRunError, MalformedLLMResponse
from forgeai.llm.parsing import expect_object
from forgeai.schemas import AgentDefinition, AgentReply, Citation, ToolResult, TurnTrace
from forgeai.tools.registry import execute_tool


def answer_question(llm, definition: AgentDefinition, question: str, store) -> TurnTrace:
    question = (question or "").strip()
    if not question:
        raise AgentRunError("The question is empty.")
    retrieved = store.query(question, definition.retrieval.top_k)
    context = _format_context(retrieved)
    tool_names = ", ".join(definition.tools) if definition.tools else "(none)"
    first_user = (
        f"CONTEXT:\n{context or '(no documents retrieved)'}\n\n"
        f"ATTACHED TOOLS: {tool_names}\n\n"
        f"QUESTION:\n{question}\n"
    )
    first = expect_object(
        llm.complete_json(system=definition.system_prompt, user=first_user),
        "Agent reply",
    )
    tool_results = _run_tools(first.get("tool_calls"), definition)
    if tool_results:
        tool_block = "\n".join(f"{item.name}: {item.output}" for item in tool_results)
        second_user = (
            f"{first_user}\nTOOL RESULTS:\n{tool_block}\n"
            "Use the tool results if they help. Set tool_calls to []."
        )
        data = expect_object(
            llm.complete_json(system=definition.system_prompt, user=second_user),
            "Agent reply",
        )
    else:
        data = first
    try:
        reply = coerce_reply(data)
    except MalformedLLMResponse as exc:
        raise AgentRunError(str(exc)) from exc
    return TurnTrace(reply=reply, retrieved=retrieved, tool_results=tool_results)


def coerce_reply(data: dict) -> AgentReply:
    if not isinstance(data, dict):
        raise MalformedLLMResponse("Agent reply must be a JSON object.")
    citations: list[Citation] = []
    raw_citations = data.get("citations") or []
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if isinstance(item, dict) and str(item.get("source", "")).strip() and str(item.get("quote", "")).strip():
                citations.append(Citation(source=str(item["source"]).strip(), quote=str(item["quote"]).strip()))
    refused = bool(data.get("refused", False))
    answer = str(data.get("answer") or "").strip()
    if not answer and not refused:
        raise MalformedLLMResponse("The model returned neither an answer nor a refusal.")
    reason = data.get("refusal_reason")
    return AgentReply(
        answer=answer,
        citations=citations,
        refused=refused,
        refusal_reason=None if reason in (None, "") else str(reason),
    )


def _run_tools(raw_calls, definition: AgentDefinition) -> list[ToolResult]:
    if not isinstance(raw_calls, list):
        return []
    results: list[ToolResult] = []
    documents_dir = Path(definition.documents_dir)
    for call in raw_calls[:3]:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name", "")).strip()
        if name not in definition.tools:
            continue
        arguments = call.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        output = execute_tool(name, arguments, documents_dir, allowed=definition.tools)
        results.append(ToolResult(name=name, arguments=arguments, output=output))
    return results


def _format_context(chunks) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(f"[source={chunk.source}]\n{chunk.text}")
    return "\n\n".join(blocks)
