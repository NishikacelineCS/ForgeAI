"""Shared text helpers used by grounding checks. Kept small on purpose."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "of", "for", "and", "or", "to", "in", "on", "at", "by",
    "with", "from", "is", "are", "was", "were", "be", "as", "that", "this",
    "these", "those", "it", "its", "their", "his", "her", "per", "about",
    "into", "than", "then", "also", "can", "may", "will", "would", "should",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def contains_span(haystack: str, needle: str) -> bool:
    """True when needle appears in haystack after whitespace and case folding."""
    folded = normalize(needle)
    if len(folded) < 12:
        return False
    return folded in normalize(haystack)


def content_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", normalize(text))
    kept: list[str] = []
    for token in tokens:
        if token.isdigit() or (token not in STOPWORDS and len(token) > 2):
            kept.append(token)
    return kept


def fact_supported(fact: str, text: str) -> bool:
    """A fact is supported when every content word appears in the text."""
    tokens = content_tokens(fact)
    if not tokens:
        return contains_span(text, fact) or normalize(fact) in normalize(text)
    haystack = set(content_tokens(text))
    return all(token in haystack for token in tokens)


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    cleaned = []
    for part in parts:
        line = part.strip(" -\t")
        words = line.split()
        if 6 <= len(words) <= 40:
            cleaned.append(line)
    return cleaned
