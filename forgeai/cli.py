"""Command line entry. `python -m forgeai run` and `python -m forgeai chat`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forgeai.config import get_settings
from forgeai.errors import ForgeAIError
from forgeai.llm.groq_client import GroqClient
from forgeai.pipeline import run_factory
from forgeai.rag.embeddings import build_embedding
from forgeai.rag.store import VectorStore
from forgeai.runtime.chat_runner import answer_question
from forgeai.schemas import AgentDefinition


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgeai", description="Build and run a ForgeAI agent.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the factory on a brief and a document folder.")
    run.add_argument("--brief", required=True, help="Path to a text file containing the brief.")
    run.add_argument("--docs", required=True, help="Folder of PDF, TXT, MD, or CSV documents.")
    run.add_argument("--out", required=True, help="Folder where artifacts will be written.")
    run.add_argument("--answers", help="Optional JSON object mapping a question to an answer.")
    run.add_argument("--interactive", action="store_true", help="Ask up to five clarifying questions in the terminal.")

    chat = sub.add_parser("chat", help="Ask one or more questions of a generated agent.")
    chat.add_argument("--agent", required=True, help="Path to agent.json.")
    chat.add_argument("--message", help="One question. Omit it to chat in a loop.")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        return _chat(args)
    except ForgeAIError as exc:
        print(f"ForgeAI stopped: {exc}")
        return 1


def _run(args) -> int:
    brief_path = Path(args.brief)
    if not brief_path.is_file():
        raise ForgeAIError(f"Brief file not found: {brief_path}")
    brief = brief_path.read_text(encoding="utf-8")
    answers = None
    if args.answers:
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    result = run_factory(
        brief,
        Path(args.docs),
        Path(args.out),
        answers=answers,
        interactive=args.interactive,
    )
    print(result.report_markdown)
    print(f"Artifacts written to {Path(args.out).resolve()}")
    return 0


def _chat(args) -> int:
    definition = AgentDefinition.model_validate_json(Path(args.agent).read_text(encoding="utf-8"))
    settings = get_settings()
    llm = GroqClient(settings)
    store = VectorStore(
        Path(definition.chroma_path),
        definition.collection_name,
        build_embedding(settings.embedding_backend),
    )

    def ask(message: str) -> None:
        trace = answer_question(llm, definition, message, store)
        reply = trace.reply
        if reply.refused:
            print(f"Refused: {reply.answer}")
            if reply.refusal_reason:
                print(f"Reason: {reply.refusal_reason}")
        else:
            print(reply.answer)
        for citation in reply.citations:
            print(f"  [{citation.source}] {citation.quote}")

    if args.message:
        ask(args.message)
        return 0
    print("ForgeAI chat. Empty line to exit.")
    while True:
        message = input("You> ").strip()
        if not message:
            return 0
        ask(message)


if __name__ == "__main__":
    raise SystemExit(main())
