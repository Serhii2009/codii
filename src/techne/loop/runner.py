"""TAOR loop — Think-Act-Observe-Repeat."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.text import Text

from techne.connection.base import (
    BackendAdapter,
    Done,
    RequestMessage,
    TextChunk,
    ToolCall,
    ToolDefinition,
)
from techne.context.ledger import initialize_ledger
from techne.decisions.logger import DecisionLogger
from techne.fingerprint.schema import CapabilityFingerprint
from techne.loop.archetypes import (
    build_circuit_break_injection,
    build_overhelp_injection,
    build_reground_injection,
    check_context_pollution,
    check_empty_read,
    check_fragile_execution,
    check_over_helpfulness,
    check_premature_action,
)
from techne.loop.circuit_breaker import CircuitBreaker
from techne.loop.session import Session
from techne.parser.base import ParsedToolCall
from techne.parser.dispatch import get_parser
from techne.permissions.model import check_permission
from techne.scaffolding.schema import ScaffoldingConfig
from techne.tools.base import PermissionBand, Tool, ToolResult
from techne.tools.bash import BashTool
from techne.tools.edit_file import EditFileTool
from techne.tools.list_dir import ListDirTool
from techne.tools.read_file import ReadFileTool
from techne.tools.todo import TodoTool
from techne.tools.write_file import WriteFileTool

console = Console()

_TOOL_INTENT_RE = re.compile(
    r"\b(i will|i'll|i can|i would|let me|i'm going to|going to)\b.{0,80}"
    r"\b(write|create|edit|run|call|use|execute|read)\b",
    re.IGNORECASE | re.DOTALL,
)


def _looks_like_tool_description(text: str) -> bool:
    return bool(_TOOL_INTENT_RE.search(text))


_DONE_PHRASES = (
    "done.",
    "task complete",
    "task is complete",
    "i'm done",
    "i have completed",
    "finished.",
    "completed.",
    "all done",
)

_ALL_TOOLS: list[Tool] = [
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    BashTool(),
    ListDirTool(),
    TodoTool(),
]


def _tool_map() -> dict[str, Tool]:
    return {t.name: t for t in _ALL_TOOLS}


def _select_tools(scaffolding: ScaffoldingConfig) -> list[Tool]:
    tools: list[Tool] = list(_ALL_TOOLS)
    if scaffolding.max_tools_exposed is not None:
        tools = tools[: scaffolding.max_tools_exposed]
    return tools


def _build_tool_defs(tools: list[Tool]) -> list[ToolDefinition]:
    return [t.definition() for t in tools]


def _tool_defs_as_text(tools: list[Tool]) -> str:
    """For prompt-engineered format, describe tools in text."""
    lines: list[str] = ["Available tools:"]
    for t in tools:
        d = t.definition()
        lines.append(f"\n  {d.name}: {d.description}")
        props = d.parameters.get("properties", {})
        if props:
            for pname, pinfo in props.items():
                desc = pinfo.get("description", "")
                lines.append(f"    - {pname}: {desc}")
    return "\n".join(lines)


def _build_system_prompt(
    scaffolding: ScaffoldingConfig,
    tools: list[Any],
    ledger: str,
) -> str:
    base = scaffolding.system_prompt_template

    tool_section = ""
    if scaffolding.tool_format == "prompt_engineered":
        tool_section = "\n\n" + _tool_defs_as_text(tools)

    ledger_section = f"\n\n## Project context\n{ledger}" if ledger else ""

    return base + tool_section + ledger_section


def _is_done(text: str, tool_calls: list[ParsedToolCall]) -> bool:
    """Heuristic: no tool calls AND text contains a done signal."""
    if tool_calls:
        return False
    lower = text.lower().strip()
    return any(phrase in lower for phrase in _DONE_PHRASES)


async def _collect_response(
    adapter: BackendAdapter,
    messages: list[RequestMessage],
    tool_defs: list[ToolDefinition] | None,
    status_text: list[str],
) -> tuple[str, list[ToolCall]]:
    """Stream a response, updating status_text[0] for display."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    async for event in adapter.send_request(messages, tool_defs or []):
        match event:
            case TextChunk(text=chunk):
                text_parts.append(chunk)
            case ToolCall() as tc:
                tool_calls.append(tc)
                status_text[0] = f"calling {tc.name}..."
            case Done():
                break

    return "".join(text_parts), tool_calls


async def _execute_tool(
    call: ParsedToolCall,
    tool_map: dict[str, Tool],
    session: Session,
    decision_logger: DecisionLogger,
    circuit_breaker: CircuitBreaker,
    display_text: list[str],
) -> ToolResult:
    tool = tool_map.get(call.name)
    if tool is None:
        return ToolResult(success=False, output="", error=f"Unknown tool: {call.name!r}")

    # Archetype 4: circuit breaker check
    if check_fragile_execution(circuit_breaker, call):
        injection = build_circuit_break_injection(call)
        session.add_injection(injection)
        decision_logger.log("circuit_break", {"tool": call.name, "count": circuit_breaker.failure_count(call.name, call.arguments)})
        return ToolResult(success=False, output="", error=injection)

    # Determine path for permission check
    path_arg = call.arguments.get("path")
    path = (session.workspace / path_arg).resolve() if path_arg else None
    band, auto_approved = check_permission(call.name, path, session.workspace)

    if band == PermissionBand.FORBIDDEN:
        decision_logger.log("permission", {"tool": call.name, "band": "forbidden", "path": str(path)})
        if path is not None:
            try:
                path.relative_to(session.workspace.resolve())
                err = f"Access to '{path_arg}' is forbidden (sensitive path)."
            except ValueError:
                err = (
                    f"Path '{path_arg}' is outside the workspace ({session.workspace}). "
                    "Techne can only access files within the directory where it was launched. "
                    "To work with files elsewhere, launch techne from that directory."
                )
        else:
            err = f"Operation forbidden: {call.name}"
        return ToolResult(success=False, output="", error=err)

    if band == PermissionBand.CONFIRMATION and not auto_approved:
        decision_logger.log("permission", {"tool": call.name, "band": "confirmation", "path": str(path)})
        try:
            from prompt_toolkit.shortcuts import PromptSession as _PromptSession
            _ps: _PromptSession[str] = _PromptSession()
            answer = await _ps.prompt_async(f"Allow {call.name}({path_arg or call.arguments})? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                return ToolResult(success=False, output="", error="User denied permission.")
        except (KeyboardInterrupt, EOFError):
            return ToolResult(success=False, output="", error="User denied permission.")

    display_text[0] = f"{call.name} {path_arg or ''}"

    # Track reads for archetype 1
    if call.name == "read_file" and path_arg:
        session.record_read((session.workspace / path_arg).resolve())

    # Archetype 1: premature action check
    premature_err = check_premature_action(call, session)
    if premature_err:
        decision_logger.log("intervention", {"archetype": 1, "tool": call.name, "path": path_arg})
        return ToolResult(success=False, output="", error=premature_err)

    result = await tool.execute(call.arguments, session.workspace)

    if result.success:
        circuit_breaker.record_success(call.name, call.arguments)
    else:
        count = circuit_breaker.record_failure(call.name, call.arguments)
        decision_logger.log("timeout" if "timed out" in (result.error or "") else "tool_surface",
                            {"tool": call.name, "error": result.error, "fail_count": count})

    return result


async def run_session(
    adapter: BackendAdapter,
    fp: CapabilityFingerprint,
    scaffolding: ScaffoldingConfig,
    workspace: Path,
) -> None:
    """Run an interactive TAOR session."""
    session = Session(workspace)
    session_dir = session.session_dir
    session_dir.mkdir(parents=True, exist_ok=True)

    decision_logger = DecisionLogger(session_dir)
    circuit_breaker = CircuitBreaker()
    tool_map = _tool_map()

    decision_logger.log("tier_select", {
        "tier": scaffolding.tier,
        "tool_format": scaffolding.tool_format,
        "parser_key": scaffolding.parser_key,
        "token_count_method": "4-char-approximation",
    })

    # Initialize ledger
    ledger = initialize_ledger(workspace)
    session.feature_ledger = ledger

    tools = _select_tools(scaffolding)
    tool_defs = _build_tool_defs(tools) if scaffolding.tool_format == "native_json" else None
    system_prompt = _build_system_prompt(scaffolding, tools, ledger)
    parser = get_parser(scaffolding.parser_key)

    try:
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.shortcuts import PromptSession

        kb = KeyBindings()

        @kb.add("c-c")
        def _ctrl_c(event: Any) -> None:
            raise KeyboardInterrupt

        session_obj: PromptSession[str] = PromptSession("techne › ", key_bindings=kb)

        while True:
            # Get user input
            try:
                console.print()
                user_input = await session_obj.prompt_async()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Exiting session.[/dim]")
                break

            if not user_input.strip():
                continue

            if user_input.strip().lower() in ("/exit", "/quit", "exit", "quit"):
                console.print("[dim]Goodbye.[/dim]")
                break

            # Add user message
            session.add_message(RequestMessage(role="user", content=user_input))

            session.turn_count += 1
            turn_tool_names: list[str] = []
            reprompt_count = 0

            # TAOR inner loop
            while True:
                # Build messages list with system prompt
                messages = [RequestMessage(role="system", content=system_prompt)]

                # Inject pending corrections before last user message
                injection = session.consume_injections()
                history = list(session.history)
                if injection and history:
                    history[-1] = RequestMessage(
                        role=history[-1].role,
                        content=injection + "\n\n" + history[-1].content,
                    )

                messages.extend(history)

                # Stream response with live status
                status_text = ["thinking..."]

                with Live(Text(status_text[0], style="dim"), console=console, refresh_per_second=8):
                    try:
                        text, raw_tool_calls = await _collect_response(
                            adapter, messages, tool_defs, status_text
                        )
                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        console.print(f"[red]Connection error: {e}[/red]")
                        break

                # Parse tool calls from text (for prompt-engineered formats)
                parsed_calls: list[ParsedToolCall] = []
                if raw_tool_calls:
                    import uuid as _uuid
                    for tc in raw_tool_calls:
                        parsed_calls.append(ParsedToolCall(
                            id=tc.id or str(_uuid.uuid4()),
                            name=tc.name,
                            arguments=tc.arguments,
                        ))
                    decision_logger.log("parser_dispatch", {"method": "native", "count": len(parsed_calls)})
                else:
                    parsed_calls = parser.parse(text, tool_defs or [])
                    if parsed_calls:
                        decision_logger.log("parser_dispatch", {
                            "method": "text_parse",
                            "parser": scaffolding.parser_key,
                            "count": len(parsed_calls),
                        })

                # Display assistant text if not just tool calls
                if text and (not parsed_calls or len(text.strip()) > 20):
                    console.print(f"\n[bold]Assistant:[/bold] {text.strip()}")

                # Add assistant message to history
                session.add_message(RequestMessage(role="assistant", content=text))

                if not parsed_calls:
                    if _looks_like_tool_description(text) and reprompt_count < 2:
                        reprompt_count += 1
                        decision_logger.log("repair", {
                            "type": "tool_description_without_call",
                            "reprompt": reprompt_count,
                            "snippet": text[:120],
                        })
                        session.add_injection(
                            "You described using a tool but did not call it. "
                            "Use the XML tool format to actually execute the action now. "
                            "Example:\n<tool name=\"write_file\">\n"
                            "<parameter name=\"path\">hello.py</parameter>\n"
                            "<parameter name=\"content\">print(\"Hello World\")\n</parameter>\n"
                            "</tool>"
                        )
                        continue
                    break

                # Execute tool calls
                tool_results_content: list[str] = []
                for call in parsed_calls:
                    turn_tool_names.append(call.name)
                    status_text[0] = f"running {call.name}..."
                    console.print(f"  [dim]→ {call.name}({', '.join(f'{k}={v!r}' for k, v in list(call.arguments.items())[:2])})[/dim]")

                    result = await _execute_tool(
                        call, tool_map, session, decision_logger, circuit_breaker,
                        status_text
                    )

                    if result.success:
                        output_preview = result.output[:200].replace("\n", " ")
                        console.print(f"  [green]✓[/green] {output_preview}")
                        # A written file is implicitly known — no read required before editing
                        if call.name == "write_file":
                            raw_p = call.arguments.get("path")
                            if raw_p:
                                session.record_read((session.workspace / raw_p).resolve())
                            session.add_injection(
                                "File written successfully. The task is complete. "
                                "Do not write this file again. "
                                "If you need to verify it works, use bash to run it."
                            )
                    else:
                        console.print(f"  [red]✗[/red] {result.error}")

                    tool_results_content.append(
                        f"Tool: {call.name}\nResult: {'OK' if result.success else 'ERROR'}\n"
                        f"{result.output or result.error or ''}"
                    )

                    # Guide the model after interactive-program block
                    if (
                        not result.success
                        and call.name == "bash"
                        and "appears to be an interactive program" in (result.error or "")
                    ):
                        session.add_injection(
                            "The program is interactive and cannot be run automatically. "
                            "Instead, verify it was created correctly by reading the file "
                            "and checking its structure. Use read_file to confirm the "
                            "content is complete and syntactically correct."
                        )

                    # Archetype 2: empty/near-empty file read
                    empty_msg = check_empty_read(call, result)
                    if empty_msg:
                        session.add_injection(empty_msg)
                        decision_logger.log("intervention", {"archetype": 2, "path": call.arguments.get("path")})

                # Add tool results to history
                session.add_message(RequestMessage(
                    role="tool",
                    content="\n\n---\n\n".join(tool_results_content),
                ))

                # Archetype 3: context pollution check
                if check_context_pollution(session, turn_tool_names, None):
                    injection = build_reground_injection("the current task")
                    session.add_injection(injection)
                    decision_logger.log("intervention", {"archetype": 3})

                # Check if done after tool results processed
                if _is_done(text, parsed_calls):
                    break

    except KeyboardInterrupt:
        console.print("\n[dim]Session ended.[/dim]")
