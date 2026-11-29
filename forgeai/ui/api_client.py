"""Small HTTP client used by the Streamlit presentation layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx


class APIError(Exception):
    """An API request failed with a user-displayable message."""


class ForgeAIAPI:
    def __init__(self, base_url: str, *, timeout: float = 180.0) -> None:
        normalized = base_url.strip().rstrip("/")
        if not normalized:
            raise ValueError("The ForgeAI API URL must not be empty.")
        self.client = httpx.Client(base_url=normalized, timeout=timeout)

    def close(self) -> None:
        self.client.close()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def start_factory(self, brief: str, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        uploads = [
            ("files", (filename, content, _content_type(filename)))
            for filename, content in files
        ]
        return self._request(
            "POST",
            "/factory/runs",
            data={"brief": brief},
            files=uploads,
        )

    def submit_answers(self, run_id: str, answers: dict[str, str]) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/factory/runs/{run_id}/answers",
            json={"answers": answers},
        )

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/factory/runs/{run_id}")

    def chat(self, agent: dict[str, Any], message: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/chat",
            json={"agent": agent, "message": message},
        )

    def _request(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        try:
            response = self.client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIError("The ForgeAI API request timed out. Try again.") from exc
        except httpx.RequestError as exc:
            raise APIError(
                f"Could not connect to the ForgeAI API at {self.client.base_url}."
            ) from exc
        if response.is_error:
            raise APIError(_error_message(response))
        try:
            payload = response.json()
        except ValueError as exc:
            raise APIError("The ForgeAI API returned an invalid response.") from exc
        if not isinstance(payload, dict):
            raise APIError("The ForgeAI API returned an unexpected response shape.")
        return payload


def discover_agents(root: Path) -> list[tuple[str, dict[str, Any]]]:
    """Find valid generated agent definitions under the API data directory."""
    from forgeai.schemas import AgentDefinition

    choices = []
    for path in sorted(Path(root).rglob("agent.json")):
        try:
            definition = AgentDefinition.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        label = f"{definition.name} — {path.parent.parent.name}"
        choices.append((label, definition.model_dump(mode="json")))
    return choices


def _error_message(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, dict):
        message = detail.get("message") or str(detail)
    elif isinstance(detail, list):
        message = "; ".join(
            str(item.get("msg", item)) if isinstance(item, dict) else str(item)
            for item in detail
        )
    else:
        message = str(detail or response.reason_phrase)
    return f"ForgeAI API returned HTTP {response.status_code}: {message}"


def _content_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return {
        ".csv": "text/csv",
        ".md": "text/markdown",
        ".pdf": "application/pdf",
        ".txt": "text/plain",
    }.get(suffix, "application/octet-stream")
