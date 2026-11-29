"""Flag topics the documents cannot support before an agent is generated."""

from __future__ import annotations

from forgeai.generation.prompt_loader import load_prompt
from forgeai.llm.parsing import expect_object
from forgeai.schemas import GroundabilityTopic, LoadedDocument, RequirementsDocument
from forgeai.textutil import content_tokens, normalize, sentences


def apply_groundability(llm, requirements: RequirementsDocument, documents: list[LoadedDocument]) -> RequirementsDocument:
    """Move unsupported topics to the refusal list.

    A topic is supported only when a lexical quote exists and the model returns
    that same quote from the documents. A model claim without a quote is unsupported.
    """
    checked: list[GroundabilityTopic] = []
    supported: list[str] = []
    refused = list(requirements.must_refuse_topics)
    for topic in requirements.must_answer_topics:
        lexical = lexical_quote(topic, documents)
        model = _ask_model(llm, topic, documents)
        quote = str(model.get("quote") or "").strip()
        quote_source = _quote_source(quote, documents)
        quote_is_real = quote_source is not None
        model_supports = str(model.get("status", "")).strip().lower() == "supported"
        if lexical and model_supports and quote_is_real:
            checked.append(
                GroundabilityTopic(
                    topic=topic,
                    status="supported",
                    quote=quote,
                    source=quote_source,
                    reason=str(model.get("reason") or "Quote found in the documents."),
                )
            )
            supported.append(topic)
        else:
            reason = _unsupported_reason(lexical, model_supports, quote_is_real, model)
            checked.append(
                GroundabilityTopic(
                    topic=topic,
                    status="unsupported",
                    quote=None,
                    source=None,
                    reason=reason,
                )
            )
            if topic not in refused:
                refused.append(topic)
    proceed = bool(supported)
    stop_reason = None
    if not proceed:
        stop_reason = (
            "Every must-answer topic is unsupported by the documents. "
            "No agent was generated, because it would have to invent the missing answers."
        )
    return requirements.model_copy(
        update={
            "must_answer_topics": supported,
            "must_refuse_topics": refused,
            "groundability": checked,
            "proceed": proceed,
            "stop_reason": stop_reason,
        }
    )


def lexical_quote(topic: str, documents: list[LoadedDocument]) -> tuple[str, str] | None:
    """Return the first sentence that shares enough content words with the topic."""
    wanted = [token for token in content_tokens(topic) if len(token) > 3]
    if not wanted:
        wanted = content_tokens(topic)
    if not wanted:
        return None
    needed = max(1, (len(wanted) + 1) // 2)
    for document in documents:
        for sentence in sentences(document.text):
            found = set(content_tokens(sentence))
            if sum(token in found for token in wanted) >= needed:
                return document.source, sentence
    return None


def _ask_model(llm, topic: str, documents: list[LoadedDocument]) -> dict:
    excerpts = []
    for document in documents:
        excerpts.append(f"SOURCE {document.source}\n{document.text[:2500]}")
    data = expect_object(
        llm.complete_json(
            system=load_prompt("groundability.md"),
            user=f"TOPIC: {topic}\n\nDOCUMENTS:\n" + "\n\n".join(excerpts),
        ),
        "Groundability",
    )
    return data


def _quote_source(quote: str, documents: list[LoadedDocument]) -> str | None:
    folded = normalize(quote)
    if len(folded) < 12:
        return None
    for document in documents:
        if folded in normalize(document.text):
            return document.source
    return None


def _unsupported_reason(lexical, model_supports: bool, quote_is_real: bool, model: dict) -> str:
    if not lexical:
        return "No document sentence shares the topic's content words."
    if not model_supports:
        return str(model.get("reason") or "The model marked the topic unsupported.")
    if not quote_is_real:
        return "The model claimed support but its quote is not in the documents."
    return "The documents do not support this topic."
