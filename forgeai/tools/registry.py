"""Tool registry and the four tools the factory may attach."""

from __future__ import annotations

import ast
import csv
import operator
from datetime import date
from pathlib import Path

import httpx

from forgeai.errors import ForgeAIError
from forgeai.schemas import LoadedDocument, RequirementsDocument

TOOL_NAMES = ("csv_lookup", "calculator", "weather", "current_date")

CATALOGUE_WORDS = (
    "csv",
    "catalogue",
    "catalog",
    "part number",
    "spare",
    "sku",
    "supplier",
    "lookup",
    "inventory",
    "price",
)
CALCULATOR_WORDS = (
    "calculat",
    "quantity",
    "how many",
    "total cost",
    "sum",
    "arithmetic",
    "order qty",
    "multiply",
)
WEATHER_WORDS = ("weather", "forecast", "temperature", "wind speed", "rain", "sea state")
DATE_WORDS = ("today", "current date", "as of today", "deadline", "expires", "expiring")


def tool_catalog() -> list[dict[str, str]]:
    return [
        {
            "name": "csv_lookup",
            "description": "Find rows in a CSV catalogue by part id, name, or supplier.",
        },
        {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression. No variables and no functions.",
        },
        {
            "name": "weather",
            "description": "Current temperature and wind for a place, from the keyless Open-Meteo API.",
        },
        {
            "name": "current_date",
            "description": "Today's date in ISO format. Use it when a rule depends on the current date.",
        },
    ]


def allowed_tools(
    brief: str,
    requirements: RequirementsDocument,
    documents: list[LoadedDocument],
) -> list[str]:
    """Tools the brief and the folder actually justify. Order follows the registry."""
    blob = " ".join(
        [
            brief,
            requirements.scope,
            requirements.audience,
            " ".join(requirements.must_answer_topics),
            " ".join(requirements.assumptions),
        ]
    ).lower()
    has_csv = any(document.kind == "csv" for document in documents)
    allowed: list[str] = []
    if has_csv and any(word in blob for word in CATALOGUE_WORDS):
        allowed.append("csv_lookup")
    if any(word in blob for word in CALCULATOR_WORDS):
        allowed.append("calculator")
    if any(word in blob for word in WEATHER_WORDS):
        allowed.append("weather")
    if any(word in blob for word in DATE_WORDS):
        allowed.append("current_date")
    return allowed


def filter_tools(proposed: list[str], allowed: list[str]) -> list[str]:
    """Keep the model's proposals only when they are in the registry and justified."""
    kept = []
    for name in proposed:
        if name in TOOL_NAMES and name in allowed and name not in kept:
            kept.append(name)
    return kept


def execute_tool(
    name: str,
    arguments: dict,
    documents_dir: Path,
    *,
    allowed: list[str],
    today: date | None = None,
) -> str:
    if name not in allowed:
        raise ForgeAIError(f"Tool {name} is not attached to this agent.")
    if name == "csv_lookup":
        return csv_lookup(documents_dir, str(arguments.get("query", "")))
    if name == "calculator":
        expression = arguments.get("expression", arguments.get("input", ""))
        return calculator(str(expression))
    if name == "weather":
        return weather(str(arguments.get("location", "")))
    if name == "current_date":
        return current_date(today)
    raise ForgeAIError(f"Unknown tool: {name}")


def csv_lookup(documents_dir: Path, query: str) -> str:
    needle = query.strip().lower()
    if not needle:
        return "CSV lookup needs a query."
    matches: list[str] = []
    for path in sorted(Path(documents_dir).rglob("*.csv")):
        try:
            rows = list(csv.reader(path.read_text(encoding="utf-8", errors="replace").splitlines()))
        except OSError as exc:
            return f"Could not read {path.name}: {exc}"
        if not rows:
            continue
        header = rows[0]
        for row in rows[1:]:
            if needle in ",".join(row).lower():
                pairs = [
                    f"{header[index]}: {cell}"
                    for index, cell in enumerate(row)
                    if index < len(header)
                ]
                matches.append(f"{path.name} | " + "; ".join(pairs))
            if len(matches) == 5:
                return "\n".join(matches)
    if not matches:
        return f"No CSV row matched {query!r}."
    return "\n".join(matches)


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculator(expression: str) -> str:
    """Arithmetic only. Names, calls, and attributes are rejected."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return "Calculator could not parse that expression."
    try:
        value = _eval_node(tree.body)
    except ForgeAIError as exc:
        return str(exc)
    except ZeroDivisionError:
        return "Calculator rejected division by zero."
    return str(value)


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ForgeAIError("Calculator accepts only numbers and + - * / % **.")


def weather(location: str) -> str:
    place = location.strip()
    if not place:
        return "Weather needs a location."
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": place, "count": 1},
            timeout=15.0,
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            return f"No Open-Meteo location matched {place!r}."
        hit = results[0]
        forecast = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": hit["latitude"],
                "longitude": hit["longitude"],
                "current": "temperature_2m,wind_speed_10m",
            },
            timeout=15.0,
        )
        forecast.raise_for_status()
        current = forecast.json().get("current") or {}
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return f"Weather lookup failed: {exc}"
    return (
        f"{hit.get('name')}: temperature {current.get('temperature_2m')} C, "
        f"wind {current.get('wind_speed_10m')} km/h."
    )


def current_date(today: date | None = None) -> str:
    return (today or date.today()).isoformat()
