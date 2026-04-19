"""Parser base types, repair framework, and shared utilities."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from techne.connection.base import ToolDefinition


@dataclass
class RepairTrace:
    """Records which repair heuristics were attempted and what they found."""
    steps_attempted: list[str] = field(default_factory=list)
    succeeded_at: str | None = None  # which step produced a parse

    def attempt(self, step: str) -> None:
        self.steps_attempted.append(step)

    def success(self, step: str) -> None:
        self.succeeded_at = step


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    repair_trace: RepairTrace = field(default_factory=RepairTrace)


class Parser(Protocol):
    def parse(self, raw_text: str, tools: list[ToolDefinition]) -> list[ParsedToolCall]:
        ...


# ── Shared repair utilities ────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json|python)?\s*(.*?)\s*```", re.DOTALL)
_THINK_RE = re.compile(
    r"<(?:think|thinking|\|begin_of_thought\|)>.*?<(?:/think|/thinking|\|end_of_thought\|)>",
    re.DOTALL | re.IGNORECASE,
)


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> and similar reasoning blocks."""
    return _THINK_RE.sub("", text).strip()


def extract_json_from_fence(text: str) -> str | None:
    """Extract JSON from a markdown code fence."""
    m = _FENCE_RE.search(text)
    return m.group(1).strip() if m else None


def try_parse_json(text: str, trace: RepairTrace) -> dict[str, Any] | None:
    """
    Apply repair heuristics in order. Returns a dict on success or None.
    Steps:
      1. strict parse
      2. lenient parse (single→double quotes, trailing commas)
      3. structural completion (close open braces)
    """
    trace.attempt("strict_parse")
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            trace.success("strict_parse")
            return result
    except json.JSONDecodeError:
        pass

    trace.attempt("lenient_parse")
    lenient = _lenient_fix(text)
    try:
        result = json.loads(lenient)
        if isinstance(result, dict):
            trace.success("lenient_parse")
            return result
    except json.JSONDecodeError:
        pass

    trace.attempt("structural_completion")
    completed = _complete_json(text)
    try:
        result = json.loads(completed)
        if isinstance(result, dict):
            trace.success("structural_completion")
            return result
    except json.JSONDecodeError:
        pass

    return None


def _lenient_fix(text: str) -> str:
    """Fix common JSON issues: single quotes, trailing commas."""
    # Replace single quotes wrapping strings (simplified — won't catch all cases)
    fixed = re.sub(r"'([^']*)'", lambda m: json.dumps(m.group(1)), text)
    # Remove trailing commas before } or ]
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    return fixed


def _complete_json(text: str) -> str:
    """Attempt to close unclosed JSON braces and brackets."""
    text = text.strip()
    opens = {"(": ")", "{": "}", "[": "]"}
    closes = set(opens.values())
    stack: list[str] = []
    in_string = False
    escape_next = False

    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in opens:
            stack.append(opens[ch])
        elif ch in closes:
            if stack and stack[-1] == ch:
                stack.pop()

    # Close open string if needed
    if in_string:
        text += '"'
    # Close open structures
    text += "".join(reversed(stack))
    return text


def normalize_arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Always return a dict. Handles stringified JSON."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def make_tool_call(name: str, arguments: dict[str, Any], trace: RepairTrace) -> ParsedToolCall:
    return ParsedToolCall(
        id=str(uuid.uuid4()),
        name=name,
        arguments=arguments,
        repair_trace=trace,
    )
