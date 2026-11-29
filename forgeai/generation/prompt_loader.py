"""Load the generation prompts that must be committed with the project."""

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing generation prompt: {path}")
    return path.read_text(encoding="utf-8")
