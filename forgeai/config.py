"""Runtime settings from the environment. Credentials are never hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from forgeai.errors import MissingAPIKeyError

load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    groq_judge_model: str
    embedding_backend: str
    embedding_model: str
    chroma_root: Path
    max_llm_retries: int = 3
    llm_timeout_seconds: float = 90.0
    max_clarifying_questions: int = 5
    max_optimizer_iterations: int = 3
    min_eval_cases: int = 20


def get_settings(*, require_api_key: bool = True) -> Settings:
    """Load settings. Tests that never call Groq can pass require_api_key=False."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if require_api_key and not api_key:
        raise MissingAPIKeyError(
            "Set GROQ_API_KEY in the environment or in a .env file. See .env.example."
        )
    model = os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
    judge = os.environ.get("GROQ_JUDGE_MODEL", "").strip() or model
    backend = os.environ.get("EMBEDDING_BACKEND", "minilm").strip() or "minilm"
    chroma_root = Path(os.environ.get("CHROMA_ROOT", "runs/chroma"))
    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        groq_judge_model=judge,
        embedding_backend=backend,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        chroma_root=chroma_root,
    )
