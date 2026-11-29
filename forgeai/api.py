"""HTTP API for factory runs and generated-agent chat."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, field_validator

from forgeai.api_state import FactoryRunStore
from forgeai.config import Settings, get_settings
from forgeai.errors import (
    AgentRunError,
    EmptyDocumentsError,
    ForgeAIError,
    GroqAPIError,
    MalformedLLMResponse,
    MissingAPIKeyError,
    MissingDocumentsError,
)
from forgeai.intake.doc_inspector import READABLE, inventory, load_documents
from forgeai.intake.interviewer import propose_questions
from forgeai.llm.groq_client import GroqClient
from forgeai.pipeline import run_factory
from forgeai.rag.embeddings import build_embedding
from forgeai.rag.store import VectorStore
from forgeai.runtime.chat_runner import answer_question
from forgeai.schemas import AgentDefinition, FactoryRunResult, TurnTrace

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
API_DATA_DIR_ENV = "FORGEAI_API_DATA_DIR"
AGENT_ROOTS_ENV = "FORGEAI_AGENT_ROOTS"

app = FastAPI(title="ForgeAI API", version="0.1.0")


@dataclass(frozen=True)
class FactoryClients:
    settings: Settings
    generator: GroqClient
    judge: GroqClient


class AnswersRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: dict[str, str] | list[str]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: AgentDefinition
    message: str

    @field_validator("message")
    @classmethod
    def message_must_not_be_empty(cls, value: str) -> str:
        message = value.strip()
        if not message:
            raise ValueError("message must not be empty")
        return message


class FactoryRunResponse(BaseModel):
    id: str
    status: Literal["preparing", "awaiting_answers", "running", "completed", "failed"]
    brief: str
    questions: list[str]
    result: dict | None = None
    error: str | None = None
    created_at: str
    updated_at: str


def api_data_dir() -> Path:
    configured = os.environ.get(API_DATA_DIR_ENV, "runs/api").strip() or "runs/api"
    return Path(configured).resolve()


def allowed_agent_roots() -> list[Path]:
    roots = [api_data_dir()]
    configured = os.environ.get(AGENT_ROOTS_ENV, "")
    for item in configured.split(os.pathsep):
        candidate = item.strip()
        if candidate:
            root = Path(candidate).resolve()
            if root not in roots:
                roots.append(root)
    return roots


def get_run_store() -> FactoryRunStore:
    return FactoryRunStore(api_data_dir() / "state.sqlite3")


def get_factory_clients() -> FactoryClients:
    settings = get_settings()
    return FactoryClients(
        settings=settings,
        generator=GroqClient(settings),
        judge=GroqClient(settings, model=settings.groq_judge_model),
    )


def get_factory_clients_provider() -> Callable[[], FactoryClients]:
    return get_factory_clients


@app.exception_handler(ForgeAIError)
async def forgeai_error_handler(_request, exc: ForgeAIError):
    status_code = _forgeai_status_code(exc)
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/factory/runs", status_code=201, response_model=FactoryRunResponse)
def create_factory_run(
    brief: str = Form(...),
    files: list[UploadFile] = File(...),
    clients: FactoryClients = Depends(get_factory_clients),
    store: FactoryRunStore = Depends(get_run_store),
) -> FactoryRunResponse:
    normalized_brief = brief.strip()
    if not normalized_brief:
        raise HTTPException(status_code=422, detail="brief must not be empty")
    uploads = _read_uploads(files)
    run_id = str(uuid.uuid4())
    run_dir = api_data_dir() / run_id
    documents_dir = run_dir / "documents"
    output_dir = run_dir / "artifacts"
    store.create(run_id, normalized_brief, documents_dir, output_dir)
    try:
        documents_dir.mkdir(parents=True, exist_ok=True)
        for filename, content in uploads:
            (documents_dir / filename).write_bytes(content)
        documents = load_documents(documents_dir)
        questions = propose_questions(clients.generator, normalized_brief, inventory(documents))
        if questions:
            store.set_intake(run_id, questions)
        else:
            if not store.start_without_questions(run_id):
                raise ForgeAIError("The factory run could not transition to running.")
            _execute_factory_run(
                run_id,
                normalized_brief,
                documents_dir,
                output_dir,
                [],
                {},
                clients,
                store,
            )
        return _response_from_record(store.get(run_id))
    except ForgeAIError as exc:
        store.fail(run_id, str(exc))
        raise HTTPException(
            status_code=_forgeai_status_code(exc),
            detail={"run_id": run_id, "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Factory run %s failed during intake setup.", run_id)
        store.fail(run_id, "The factory run failed during intake setup.")
        raise HTTPException(
            status_code=500,
            detail={
                "run_id": run_id,
                "message": "The factory run failed during intake setup.",
            },
        ) from exc


@app.post("/factory/runs/{run_id}/answers", response_model=FactoryRunResponse)
def submit_factory_answers(
    run_id: str,
    payload: AnswersRequest,
    clients_provider: Callable[[], FactoryClients] = Depends(get_factory_clients_provider),
    store: FactoryRunStore = Depends(get_run_store),
) -> FactoryRunResponse:
    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Factory run not found.")
    if record["status"] != "awaiting_answers":
        raise HTTPException(
            status_code=409,
            detail=f"Factory run does not accept answers while status is {record['status']}.",
        )
    _validate_answers(payload.answers, record["questions"])
    if not store.claim_answers(run_id, payload.answers):
        raise HTTPException(
            status_code=409,
            detail="The factory run has already been continued or is no longer awaiting answers.",
        )
    try:
        clients = clients_provider()
        _execute_factory_run(
            run_id,
            record["brief"],
            Path(record["documents_dir"]),
            Path(record["output_dir"]),
            record["questions"],
            payload.answers,
            clients,
            store,
        )
        return _response_from_record(store.get(run_id))
    except ForgeAIError as exc:
        store.fail(run_id, str(exc))
        raise HTTPException(
            status_code=_forgeai_status_code(exc),
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Factory run %s failed while generating its agent.", run_id)
        store.fail(run_id, "The factory run failed unexpectedly.")
        raise HTTPException(
            status_code=500,
            detail="The factory run failed unexpectedly.",
        ) from exc


@app.get("/factory/runs/{run_id}", response_model=FactoryRunResponse)
def get_factory_run(
    run_id: str,
    store: FactoryRunStore = Depends(get_run_store),
) -> FactoryRunResponse:
    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Factory run not found.")
    return _response_from_record(record)


@app.post("/chat", response_model=TurnTrace)
def chat_with_agent(
    payload: ChatRequest,
    clients: FactoryClients = Depends(get_factory_clients),
) -> TurnTrace:
    definition = payload.agent
    chroma_path = Path(definition.chroma_path)
    documents_dir = Path(definition.documents_dir)
    if not any(
        _is_within(chroma_path, root) and _is_within(documents_dir, root)
        for root in allowed_agent_roots()
    ):
        raise HTTPException(
            status_code=403,
            detail=(
                "Agent ChromaDB and documents paths must be inside an allowed agent root. "
                f"Configure {AGENT_ROOTS_ENV} to allow an additional trusted directory."
            ),
        )
    if not chroma_path.is_dir():
        raise HTTPException(status_code=422, detail="Agent ChromaDB path does not exist.")
    if not documents_dir.is_dir():
        raise HTTPException(status_code=422, detail="Agent documents directory does not exist.")
    store = VectorStore(
        chroma_path,
        definition.collection_name,
        build_embedding(clients.settings.embedding_backend),
    )
    return answer_question(clients.generator, definition, payload.message, store)


def _read_uploads(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    if not files:
        raise HTTPException(status_code=422, detail="At least one document file is required.")
    uploads: list[tuple[str, bytes]] = []
    seen_names: set[str] = set()
    try:
        for upload in files:
            raw_name = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
            if not raw_name or Path(raw_name).suffix.lower() not in READABLE:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported document type for {raw_name or 'unnamed upload'}.",
                )
            name_key = raw_name.casefold()
            if name_key in seen_names:
                raise HTTPException(
                    status_code=422,
                    detail=f"Duplicate document filename: {raw_name}.",
                )
            seen_names.add(name_key)
            content = upload.file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{raw_name} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload limit.",
                )
            uploads.append((raw_name, content))
    finally:
        for upload in files:
            upload.file.close()
    return uploads


def _validate_answers(answers: dict[str, str] | list[str], questions: list[str]) -> None:
    if isinstance(answers, list) and len(answers) > len(questions):
        raise HTTPException(
            status_code=422,
            detail=f"At most {len(questions)} answers may be submitted.",
        )
    if isinstance(answers, dict):
        unknown = set(answers) - set(questions)
        if unknown:
            raise HTTPException(
                status_code=422,
                detail="Answer keys must match the questions returned by this run.",
            )


def _execute_factory_run(
    run_id: str,
    brief: str,
    documents_dir: Path,
    output_dir: Path,
    questions: list[str],
    answers: dict | list,
    clients: FactoryClients,
    store: FactoryRunStore,
) -> FactoryRunResult:
    result = run_factory(
        brief,
        documents_dir,
        output_dir,
        answers=answers,
        clarifying_questions=questions,
        llm=clients.generator,
        judge_llm=clients.judge,
        settings=clients.settings,
    )
    store.complete(run_id, result.model_dump(mode="json"))
    return result


def _response_from_record(record: dict | None) -> FactoryRunResponse:
    if record is None:
        raise HTTPException(status_code=404, detail="Factory run not found.")
    return FactoryRunResponse(
        id=record["id"],
        status=record["status"],
        brief=record["brief"],
        questions=record["questions"] or [],
        result=record["result"],
        error=record["error"],
        created_at=record["created_at"],
        updated_at=record["updated_at"],
    )


def _forgeai_status_code(exc: ForgeAIError) -> int:
    if isinstance(exc, MissingAPIKeyError):
        return 503
    if isinstance(exc, (GroqAPIError, MalformedLLMResponse)):
        return 502
    if isinstance(exc, AgentRunError):
        return 502
    if isinstance(exc, (EmptyDocumentsError, MissingDocumentsError)):
        return 422
    return 422


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False
    return True
