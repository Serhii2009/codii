"""Four failure archetype detectors + interventions."""
from __future__ import annotations

from pathlib import Path

from techne.loop.circuit_breaker import CircuitBreaker
from techne.loop.session import Session
from techne.parser.base import ParsedToolCall
from techne.tools.base import ToolResult


def check_premature_action(
    call: ParsedToolCall,
    session: Session,
) -> str | None:
    """
    Archetype 1: model tries to write/edit a file it has not read.
    Returns an error message to return as the tool result, or None to proceed.
    """
    if call.name not in ("write_file", "edit_file"):
        return None

    raw_path = call.arguments.get("path", "")
    if not raw_path:
        return None

    target = (session.workspace / raw_path).resolve()

    if target not in session.reads_this_session and target.exists():
        return (
            f"Cannot edit '{raw_path}' without reading it first. "
            f"Please call read_file('{raw_path}') before editing."
        )
    return None


def check_empty_read(call: ParsedToolCall, result: ToolResult) -> str | None:
    """
    Archetype 2 (early): read_file returned empty or near-empty content.
    Inject a reminder so the model doesn't assume the file has content.
    """
    if call.name != "read_file" or not result.success:
        return None
    raw_path = call.arguments.get("path", "")
    line_count = len(result.output.splitlines())
    if line_count >= 5:
        return None
    qualifier = "empty" if line_count == 0 else f"nearly empty ({line_count} lines)"
    return (
        f"The file '{raw_path}' is {qualifier}. "
        f"Do not assume it has content. Write the complete code now."
    )


def check_over_helpfulness(
    call: ParsedToolCall,
    result: ToolResult,
    next_model_text: str,
) -> bool:
    """
    Archetype 2: tool returned "not found" but model acted as if it succeeded.
    Returns True if the archetype fired (caller injects acknowledgment).
    """
    if result.success:
        return False

    not_found_signals = ("not found", "no matches", "no such file", "does not exist")
    error_text = (result.error or result.output).lower()
    if not any(sig in error_text for sig in not_found_signals):
        return False

    # If model's next text doesn't acknowledge failure, archetype fires
    acknowledgment_signals = ("not found", "doesn't exist", "no match", "failed", "error", "unable")
    return not any(sig in next_model_text.lower() for sig in acknowledgment_signals)


def build_overhelp_injection(call: ParsedToolCall, result: ToolResult) -> str:
    return (
        f"Note: the previous {call.name} call failed with: {result.error or result.output}. "
        f"Please acknowledge this failure before continuing."
    )


def check_context_pollution(
    session: Session,
    tool_call_names: list[str],
    active_todo_description: str | None,
) -> bool:
    """
    Archetype 3: tool calls this turn don't match the active todo.
    Simple heuristic: if model is calling bash repeatedly with no reads/writes
    while a coding todo is active, it may be going off-task.
    Returns True if re-grounding is needed.
    """
    if not active_todo_description or not tool_call_names:
        return False

    if len(tool_call_names) < 3:
        return False

    # If all calls are bash and active todo mentions file editing, flag it
    all_bash = all(n == "bash" for n in tool_call_names)
    todo_is_file_task = any(
        kw in active_todo_description.lower()
        for kw in ("create", "edit", "write", "file", "add", "implement")
    )
    return all_bash and todo_is_file_task


def build_reground_injection(active_todo: str) -> str:
    return f"Remember: your current task is: {active_todo}. Stay focused on completing it."


def check_fragile_execution(
    circuit_breaker: CircuitBreaker,
    call: ParsedToolCall,
) -> bool:
    """Archetype 4: same tool+args pattern failed 3 times. Returns True if fired."""
    return circuit_breaker.is_open(call.name, call.arguments)


def build_circuit_break_injection(call: ParsedToolCall) -> str:
    return (
        f"The approach of calling {call.name} with similar arguments has failed "
        f"three times in a row. Please try a completely different approach."
    )
