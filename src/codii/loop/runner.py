"""TAOR loop — Think-Act-Observe-Repeat."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from codii.connection.base import (
    BackendAdapter,
    Done,
    RequestMessage,
    TextChunk,
    ToolCall,
    ToolDefinition,
)
from codii.context.ledger import initialize_ledger
from codii.decisions.logger import DecisionLogger
from codii.fingerprint.schema import CapabilityFingerprint
from codii.loop.archetypes import (
    build_circuit_break_injection,
    build_overhelp_injection,
    build_reground_injection,
    check_context_pollution,
    check_empty_read,
    check_fragile_execution,
    check_over_helpfulness,
    check_premature_action,
)
from codii.loop.circuit_breaker import CircuitBreaker
from codii.loop.session import Session
from codii.parser.base import ParsedToolCall
from codii.parser.dispatch import get_parser
from codii.permissions.model import check_permission
from codii.scaffolding.schema import ScaffoldingConfig
from codii.scaffolding.selector import select_scaffolding
from codii.tools.base import PermissionBand, Tool, ToolResult
from codii.replay.transcript import TranscriptWriter
from codii.tools.bash import BashTool
from codii.tools.edit_file import EditFileTool
from codii.tools.list_dir import ListDirTool
from codii.tools.read_file import ReadFileTool
from codii.tools.spawn_subagent import BUILTIN_AGENTS, SpawnSubagentTool
from codii.tools.todo import TodoTool
from codii.tools.write_file import WriteFileTool

console = Console()

_TOOL_INTENT_RE = re.compile(
    r"\b(i will|i'll|i can|i would|let me|i'm going to|going to)\b.{0,80}"
    r"\b(write|create|edit|run|call|use|execute|read)\b",
    re.IGNORECASE | re.DOTALL,
)


def _looks_like_tool_description(text: str) -> bool:
    return bool(_TOOL_INTENT_RE.search(text))


_FENCE_WRAP_RE = re.compile(r"^```\w*\n(.*?)\n?```\s*$", re.DOTALL)
_LITERAL_NEWLINE_RE = re.compile(r"(?<!\\)\\n")


def _normalize_response_text(text: str) -> str:
    """Strip formatting artifacts before terminal display.

    Unwraps a single code fence if it wraps the entire response, and converts
    literal backslash-n escape sequences to real newlines. Applied to display
    only — the raw text is preserved in history for the parser.
    """
    text = text.strip()
    m = _FENCE_WRAP_RE.match(text)
    if m:
        text = m.group(1).strip()
    text = _LITERAL_NEWLINE_RE.sub("\n", text)
    return text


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
    SpawnSubagentTool(),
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


def _render_plan_panel(steps: list[str], statuses: list[str], title: str = "Plan") -> None:
    """Print a Rich panel showing plan steps with status indicators."""
    table = Table.grid(padding=(0, 1))
    table.add_column(width=2)
    table.add_column()
    icons = {
        "completed": "[green]✓[/green]",
        "active": "[bold cyan]▶[/bold cyan]",
        "pending": "[dim]□[/dim]",
    }
    for i, (step, status) in enumerate(zip(steps, statuses), 1):
        icon = icons.get(status, "[dim]□[/dim]")
        if status == "active":
            label = f"[bold]{i}. {step}[/bold]"
        elif status == "completed":
            label = f"[dim]{i}. {step}[/dim]"
        else:
            label = f"{i}. {step}"
        table.add_row(icon, label)
    completed = statuses.count("completed")
    total = len(steps)
    footer = f"[dim]Step {completed + 1} of {total}[/dim]" if total > 0 else None
    console.print(Panel(
        table,
        title=f"[bold]{title}[/bold]",
        subtitle=footer,
        border_style="cyan",
        padding=(0, 1),
    ))


def _write_plan_to_disk(steps: list[str], path: "Path") -> None:
    path.write_text("# Plan\n\n" + "".join(f"{i}. {s}\n" for i, s in enumerate(steps, 1)))


def _extract_edit_scope(user_input: str, workspace: "Path") -> "set[Path]":
    """Extract file paths mentioned in user input that exist in workspace."""
    candidates = re.findall(
        r'[\w./\\-]+\.(?:py|js|ts|json|toml|yaml|yml|md|txt|sh|rs|go|c|cpp|h|java|rb)',
        user_input,
    )
    scope: set[Path] = set()
    for c in candidates:
        p = (workspace / c).resolve()
        try:
            p.relative_to(workspace.resolve())
            if p.exists():
                scope.add(p)
        except ValueError:
            pass
    return scope


async def _edit_steps_inline(steps: list[str], prompt_session: Any) -> list[str]:
    """Interactive inline step editor. Enter=keep, 'd'=delete, text=replace."""
    console.print("[dim]Edit each step (Enter=keep, 'd'=delete, new text=replace):[/dim]")
    result = []
    for i, step in enumerate(steps, 1):
        console.print(f"  [dim]{i}.[/dim] {step}")
        try:
            edited = (await prompt_session.prompt_async(f"  {i} › ")).strip()
        except (KeyboardInterrupt, EOFError):
            result.append(step)
            continue
        if edited == "d":
            continue
        result.append(edited if edited else step)
    return result


async def _ask_plan_approval() -> str:
    """Keyboard-driven approve / edit / reject selector. Returns one of those strings."""
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings as _KB
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.formatted_text import HTML

    options = ["approve", "edit", "reject"]

    class _State:
        selected = 0
        result = "reject"

    state = _State()

    def _display():
        parts = []
        for i, opt in enumerate(options):
            if i == state.selected:
                parts.append(f"<b><ansicyan>❯ {opt.capitalize()}</ansicyan></b>")
            else:
                parts.append(f"<ansiwhite>  {opt.capitalize()}</ansiwhite>")
        return HTML("    ".join(parts))

    kb = _KB()

    @kb.add("right")
    @kb.add("tab")
    def _right(event):
        state.selected = (state.selected + 1) % len(options)
        event.app.invalidate()

    @kb.add("left")
    @kb.add("s-tab")
    def _left(event):
        state.selected = (state.selected - 1) % len(options)
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event):
        state.result = options[state.selected]
        event.app.exit()

    @kb.add("a")
    def _approve(event):
        state.result = "approve"
        event.app.exit()

    @kb.add("e")
    def _edit(event):
        state.result = "edit"
        event.app.exit()

    @kb.add("n")
    def _reject(event):
        state.result = "reject"
        event.app.exit()

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event):
        state.result = "reject"
        event.app.exit()

    control = FormattedTextControl(_display, focusable=True)
    layout = Layout(Window(content=control), focused_element=control)
    app = Application(layout=layout, key_bindings=kb, full_screen=False)
    await app.run_async()
    return state.result


async def _ask_tool_confirm(tool_name: str, arg: str) -> bool:
    """Keyboard-driven Allow / Deny prompt for tool permission. Returns True if allowed."""
    import sys as _sys
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings as _KB
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.formatted_text import HTML

    console.print(f"\n  [bold]{tool_name}[/bold]({arg})")

    if not _sys.stdout.isatty():
        return True  # non-TTY: auto-allow (tests, CI)

    class _State:
        selected = 0  # 0=Allow, 1=Deny

    state = _State()

    def _display():
        parts = []
        for i, (label, color) in enumerate([("Allow", "ansigreen"), ("Deny", "ansired")]):
            if i == state.selected:
                parts.append(f"<b><{color}>❯ {label}</{color}></b>")
            else:
                parts.append(f"  {label}")
        return HTML("    ".join(parts))

    kb = _KB()

    @kb.add("right")
    @kb.add("tab")
    def _right(event):
        state.selected = (state.selected + 1) % 2
        event.app.invalidate()

    @kb.add("left")
    @kb.add("s-tab")
    def _left(event):
        state.selected = (state.selected - 1) % 2
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event):
        event.app.exit()

    @kb.add("y")
    @kb.add("Y")
    def _yes(event):
        state.selected = 0
        event.app.exit()

    @kb.add("n")
    @kb.add("N")
    @kb.add("escape")
    @kb.add("c-c")
    def _no(event):
        state.selected = 1
        event.app.exit()

    control = FormattedTextControl(_display, focusable=True)
    layout = Layout(Window(content=control), focused_element=control)
    app = Application(layout=layout, key_bindings=kb, full_screen=False)
    await app.run_async()
    console.print()
    return state.selected == 0


async def _ask_step_action(step_num: int, total: int) -> str:
    """Keyboard prompt between plan steps. Returns 'continue', 'skip', or 'quit'."""
    import sys as _sys
    from prompt_toolkit import Application
    from prompt_toolkit.key_binding import KeyBindings as _KB
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.formatted_text import HTML

    if not _sys.stdout.isatty():
        return "continue"  # non-TTY: auto-continue (tests, CI)

    options = ["continue", "skip", "quit"]
    labels = {"continue": "[Enter] continue", "skip": "[s] skip", "quit": "[q] quit"}

    class _State:
        selected = 0

    state = _State()

    def _display():
        parts = []
        for i, opt in enumerate(options):
            if i == state.selected:
                parts.append(f"<b><ansicyan>❯ {labels[opt]}</ansicyan></b>")
            else:
                parts.append(f"  <ansiwhite>{labels[opt]}</ansiwhite>")
        return HTML(f"  <b>▶ Step {step_num}/{total}</b>    " + "    ".join(parts))

    kb = _KB()

    @kb.add("right")
    @kb.add("tab")
    def _right(event):
        state.selected = (state.selected + 1) % len(options)
        event.app.invalidate()

    @kb.add("left")
    @kb.add("s-tab")
    def _left(event):
        state.selected = (state.selected - 1) % len(options)
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event):
        event.app.exit()

    @kb.add("s")
    def _skip(event):
        state.selected = 1
        event.app.exit()

    @kb.add("q")
    @kb.add("escape")
    @kb.add("c-c")
    def _quit(event):
        state.selected = 2
        event.app.exit()

    control = FormattedTextControl(_display, focusable=True)
    layout = Layout(Window(content=control), focused_element=control)
    app = Application(layout=layout, key_bindings=kb, full_screen=False)
    await app.run_async()
    console.print()
    return options[state.selected]


async def _collect_response(
    adapter: BackendAdapter,
    messages: list[RequestMessage],
    tool_defs: list[ToolDefinition] | None,
    status_text: list[str],
    streamed_text: list[str] | None = None,
    live: Any = None,
    think_delimiter: str | None = None,
) -> tuple[str, list[ToolCall]]:
    """Stream a response, updating the live display token-by-token."""
    from rich.text import Text as _Text

    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    in_think = False
    think_open = think_delimiter or ""
    think_close = think_open.replace("<", "</") if think_open else ""

    async for event in adapter.send_request(messages, tool_defs or []):
        match event:
            case TextChunk(text=chunk):
                text_parts.append(chunk)
                if streamed_text is not None:
                    streamed_text.append(chunk)
                    # Update thinking-block state
                    combined = "".join(streamed_text)
                    if think_open and think_open in combined:
                        in_think = think_close not in combined
                    if live is not None:
                        visible = combined[-2000:] if len(combined) > 2000 else combined
                        style = "dim italic" if in_think else ""
                        live.update(_Text(visible, style=style, no_wrap=False))
            case ToolCall() as tc:
                tool_calls.append(tc)
                status_text[0] = f"calling {tc.name}..."
            case Done():
                break

    # Final frame: render as Markdown when there are no tool calls
    if live is not None and text_parts and not tool_calls:
        from rich.markdown import Markdown as _MD
        try:
            live.update(_MD("".join(text_parts)))
        except Exception:
            pass  # preserve plain-text fallback already shown

    return "".join(text_parts), tool_calls


async def _execute_tool(
    call: ParsedToolCall,
    tool_map: dict[str, Tool],
    session: Session,
    decision_logger: DecisionLogger,
    circuit_breaker: CircuitBreaker,
    display_text: list[str],
    prompt_session: Any,
    adapter: BackendAdapter | None = None,
    scaffolding: ScaffoldingConfig | None = None,
) -> ToolResult:
    # Recursion guard: subagents cannot spawn other subagents
    if call.name == "spawn_subagent" and session.is_subagent:
        decision_logger.log("intervention", {"reason": "subagent_recursion_blocked", "tool": call.name})
        return ToolResult(success=False, output="", error="Subagents cannot spawn other subagents.")

    tool = tool_map.get(call.name)
    if tool is None:
        available = ", ".join(sorted(tool_map.keys()))
        session.add_injection(
            f"Tool '{call.name}' does not exist. "
            f"The available tools are: {available}. "
            "Please retry using one of these exact tool names."
        )
        return ToolResult(
            success=False, output="",
            error=(
                f"Unknown tool: {call.name!r}. "
                f"Available tools: {available}. "
                "Use one of these exact tool names."
            ),
        )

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
                    "Codii can only access files within the directory where it was launched. "
                    "To work with files elsewhere, launch codii from that directory."
                )
        else:
            err = f"Operation forbidden: {call.name}"
        return ToolResult(success=False, output="", error=err)

    if band == PermissionBand.CONFIRMATION and not auto_approved:
        decision_logger.log("permission", {"tool": call.name, "band": "confirmation", "path": str(path)})
        if session.auto_mode:
            console.print(f"  [dim][auto] {call.name}({path_arg or ''}) → allowed[/dim]")
        else:
            try:
                allowed = await _ask_tool_confirm(call.name, path_arg or "")
                if not allowed:
                    return ToolResult(success=False, output="", error="User denied permission.")
            except (KeyboardInterrupt, EOFError):
                return ToolResult(success=False, output="", error="User denied permission.")

    display_text[0] = f"{call.name} {path_arg or ''}"

    # Edit mode scope discipline: prompt before out-of-scope writes
    if (
        session.mode == "edit"
        and session.edit_scope
        and call.name in ("write_file", "edit_file")
        and path is not None
        and path.resolve() not in {p.resolve() for p in session.edit_scope}
    ):
        names = ", ".join(p.name for p in session.edit_scope)
        console.print(f"\n  [yellow]⚠[/yellow] {path_arg} is outside edit scope ({names})")
        try:
            allowed = await _ask_tool_confirm("out-of-scope write", path_arg or "")
            if not allowed:
                return ToolResult(success=False, output="", error="Out-of-scope write rejected.")
        except (KeyboardInterrupt, EOFError):
            return ToolResult(success=False, output="", error="Out-of-scope write rejected.")

    # Track reads for archetype 1
    if call.name == "read_file" and path_arg:
        session.record_read((session.workspace / path_arg).resolve())

    # Archetype 1: premature action check
    premature_err = check_premature_action(call, session)
    if premature_err:
        decision_logger.log("intervention", {"archetype": 1, "tool": call.name, "path": path_arg})
        return ToolResult(success=False, output="", error=premature_err)

    # Special execution for spawn_subagent — needs adapter and scaffolding context
    if call.name == "spawn_subagent" and adapter is not None and scaffolding is not None:
        result = await _run_subagent(
            agent_name=call.arguments.get("agent", ""),
            task=call.arguments.get("task", ""),
            adapter=adapter,
            scaffolding=scaffolding,
            workspace=session.workspace,
            parent_session=session,
            decision_logger=decision_logger,
        )
    else:
        result = await tool.execute(call.arguments, session.workspace)

    if result.success:
        circuit_breaker.record_success(call.name, call.arguments)
    else:
        count = circuit_breaker.record_failure(call.name, call.arguments)
        decision_logger.log("timeout" if "timed out" in (result.error or "") else "tool_surface",
                            {"tool": call.name, "error": result.error, "fail_count": count})

    return result


_PLAN_TRIGGERS_RE = re.compile(
    r"\b(refactor|migrate|implement|set up|create a new|redesign|restructure|"
    r"add.{0,30}endpoint|move all|port|convert|extract|split into|break (up|out))\b",
    re.IGNORECASE,
)

_PLAN_STEP_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)", re.MULTILINE)

_PLANNER_SYSTEM = (
    "You are a planning agent. Given a coding task, produce a numbered execution plan.\n"
    "For each step, write: step number, a short description, and which files it will touch.\n"
    "Format: numbered list like '1. Description (files: foo.py, bar.py)'\n"
    "Do not execute anything. Plan only. Return the plan and nothing else."
)


def _should_plan(user_input: str) -> bool:
    stripped = user_input.strip()
    return stripped.startswith("/plan") or bool(_PLAN_TRIGGERS_RE.search(stripped))


async def _generate_plan(
    adapter: BackendAdapter,
    task: str,
    system_prompt: str,
) -> list[str]:
    """Ask the model for a numbered plan. Returns list of step strings."""
    from codii.connection.base import collect_response, RequestMessage as _RM

    text, _, _ = await collect_response(
        adapter,
        messages=[
            _RM(role="system", content=_PLANNER_SYSTEM),
            _RM(role="user", content=task),
        ],
    )
    steps = [m.group(2).strip() for m in _PLAN_STEP_RE.finditer(text)]
    return steps if steps else [text.strip()]


async def _generate_revised_plan(
    adapter: BackendAdapter,
    current_steps: list[str],
    modification: str,
) -> list[str]:
    """Ask the model to revise an existing plan given a modification request."""
    from codii.connection.base import collect_response, RequestMessage as _RM

    plan_text = "\n".join(f"{i}. {s}" for i, s in enumerate(current_steps, 1))
    msg = (
        f"Current plan:\n{plan_text}\n\n"
        f"Modification request: {modification}\n\n"
        "Produce a revised numbered plan. Return only the plan."
    )
    text, _, _ = await collect_response(
        adapter,
        messages=[
            _RM(role="system", content=_PLANNER_SYSTEM),
            _RM(role="user", content=msg),
        ],
    )
    steps = [m.group(2).strip() for m in _PLAN_STEP_RE.finditer(text)]
    return steps if steps else []


def _plans_identical(a: list[str], b: list[str]) -> bool:
    """Normalized plan comparison: strip numbering, whitespace, and case."""
    _lead_num = re.compile(r"^\d+[.)]\s*")
    def _norm(steps: list[str]) -> list[str]:
        return [_lead_num.sub("", s).strip().lower() for s in steps]
    return _norm(a) == _norm(b)


async def _present_plan(
    steps: list[str],
    prompt_session: Any,
) -> bool:
    """Display plan and return True if approved, False if rejected."""
    from rich.console import Console as _Con
    _con = _Con()
    _con.print("\n[bold cyan]Plan:[/bold cyan]")
    for i, step in enumerate(steps, 1):
        _con.print(f"  [cyan]{i}.[/cyan] {step}")
    _con.print()
    try:
        answer = await prompt_session.prompt_async(
            f"[{len(steps)} steps] Press Enter to approve, 'n' to reject: "
        )
        return answer.strip().lower() not in ("n", "no", "reject")
    except (KeyboardInterrupt, EOFError):
        return False


async def _auto_verify(
    session: "Session",
    tool_map: dict[str, Tool],
    decision_logger: DecisionLogger,
) -> None:
    """Auto mode: verify written files exist and Python files are syntax-clean."""
    bash = tool_map.get("bash")
    if not bash:
        return

    from codii.parser.base import ParsedToolCall as _PTC
    for p in session.recent_writes[-5:]:  # check last 5 writes
        if not p.exists():
            msg = f"Verification failed: {p} was not created."
            console.print(f"  [yellow]⚠[/yellow] {msg}")
            session.add_injection(f"Task declared complete but {msg} Please fix.")
            decision_logger.log("intervention", {"archetype": "auto_verify", "path": str(p), "error": "file_missing"})
            return
        if p.suffix == ".py":
            dummy_call = _PTC(id="verify", name="bash", arguments={"command": f"python -m py_compile {p}"})
            result = await bash.execute(dummy_call.arguments, session.workspace)
            if not result.success:
                msg = f"Syntax error in {p.name}: {result.error}"
                console.print(f"  [yellow]⚠[/yellow] {msg}")
                session.add_injection(f"Task declared complete but verification failed: {msg}. Please fix.")
                decision_logger.log("intervention", {"archetype": "auto_verify", "path": str(p), "error": result.error})
                return


async def _run_subagent(
    agent_name: str,
    task: str,
    adapter: BackendAdapter,
    scaffolding: ScaffoldingConfig,
    workspace: Path,
    parent_session: "Session",
    decision_logger: DecisionLogger,
) -> ToolResult:
    """Execute a built-in subagent with its restricted tool set and isolated context."""
    agent_cfg = BUILTIN_AGENTS.get(agent_name)
    if not agent_cfg:
        return ToolResult(
            success=False, output="",
            error=f"Unknown subagent '{agent_name}'. Available: {', '.join(BUILTIN_AGENTS)}.",
        )

    allowed_tools: list[Tool] = [t for t in _ALL_TOOLS if t.name in agent_cfg["tools"]]
    agent_tool_defs = [t.definition() for t in allowed_tools] if scaffolding.tool_format == "native_json" else None
    agent_tool_map = {t.name: t for t in allowed_tools}

    sub_session = Session(workspace, is_subagent=True)
    parser = get_parser(scaffolding.parser_key)
    system_prompt = agent_cfg["system"]
    max_turns = agent_cfg["max_turns"]

    sub_session.add_message(RequestMessage(role="user", content=task))
    final_text = ""

    for _ in range(max_turns):
        messages = [RequestMessage(role="system", content=system_prompt)] + list(sub_session.history)
        try:
            text, raw_tc = await _collect_response(adapter, messages, agent_tool_defs, [""])
        except Exception as e:
            return ToolResult(success=False, output="", error=f"Subagent error: {e}")

        sub_session.add_message(RequestMessage(role="assistant", content=text))
        final_text = text

        parsed: list[ParsedToolCall] = []
        if raw_tc:
            import uuid as _uuid
            for tc in raw_tc:
                parsed.append(ParsedToolCall(id=tc.id or str(_uuid.uuid4()), name=tc.name, arguments=tc.arguments))
        else:
            raw_parsed = parser.parse(text, agent_tool_defs or [])
            parsed = [c for c in raw_parsed if c.name != "__repair_failed__"]

        if not parsed:
            break

        tool_results: list[str] = []
        for call in parsed:
            tool = agent_tool_map.get(call.name)
            if not tool:
                tool_results.append(f"Tool: {call.name}\nResult: ERROR\nNot available to this subagent.")
                continue
            result = await tool.execute(call.arguments, workspace)
            tool_results.append(
                f"Tool: {call.name}\nResult: {'OK' if result.success else 'ERROR'}\n"
                f"{result.output or result.error or ''}"
            )

        sub_session.add_message(RequestMessage(role="tool", content="\n\n---\n\n".join(tool_results)))

    decision_logger.log("subagent", {"agent": agent_name, "task": task[:100], "turns": sub_session.turn_count})
    return ToolResult(success=True, output=final_text, error=None)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _history_tokens(history: list[RequestMessage]) -> int:
    return sum(_estimate_tokens(m.content) for m in history)


_SUMMARIZE_PROMPT = (
    "You are a context summarizer. The following is a conversation history. "
    "Produce a compact factual summary of: what task was being worked on, "
    "which files were read or modified, key findings, and the current state. "
    "Be concise — 3 to 8 sentences maximum. Do not include tool call details.\n\n"
    "Conversation:\n{history}"
)


async def _compact_context(
    session: Session,
    adapter: BackendAdapter,
    decision_logger: DecisionLogger,
    system_prompt: str,
) -> None:
    """Compact session history to fit within effective context."""
    from codii.connection.base import collect_response, RequestMessage as _RM

    before_tokens = _history_tokens(session.history)

    # Always preserve the last 6 messages (3 turns) verbatim
    keep_tail = session.history[-6:]
    to_summarize = session.history[:-6]

    if not to_summarize:
        return  # nothing to compact

    history_text = "\n".join(
        f"{m.role.upper()}: {m.content[:500]}" for m in to_summarize
    )
    summary_prompt = _SUMMARIZE_PROMPT.format(history=history_text[:8000])

    try:
        summary_text, _, _ = await collect_response(
            adapter,
            messages=[
                _RM(role="system", content=system_prompt),
                _RM(role="user", content=summary_prompt),
            ],
        )
    except Exception:
        summary_text = f"[Context compacted: {len(to_summarize)} earlier messages summarized]"

    summary_msg = _RM(role="user", content=f"[Context summary]\n{summary_text.strip()}")
    session.history = [summary_msg] + list(keep_tail)

    after_tokens = _history_tokens(session.history)
    reduction = 1.0 - (after_tokens / max(before_tokens, 1))

    decision_logger.log("compact", {
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "summarized_messages": len(to_summarize),
        "preserved_messages": len(keep_tail),
        "reduction_pct": round(reduction * 100, 1),
    })

    if reduction < 0.20:
        # Compaction barely helped — back off for 5 turns to avoid infinite loop
        session.compaction_cooldown = 5
        decision_logger.log("compact", {"warning": "low_reduction", "cooldown_turns": 5})


async def run_session(
    adapter: BackendAdapter,
    fp: CapabilityFingerprint,
    scaffolding: ScaffoldingConfig,
    workspace: Path,
    *,
    auto_mode: bool = False,
) -> None:
    """Run an interactive TAOR session."""
    session = Session(workspace, auto_mode=auto_mode)
    session_dir = session.session_dir
    session_dir.mkdir(parents=True, exist_ok=True)

    decision_logger = DecisionLogger(session_dir)
    circuit_breaker = CircuitBreaker()
    tool_map = _tool_map()

    # Transcript writer — records every session event for replay
    fp_summary = {
        "family": fp.capabilities.family,
        "tier": fp.capabilities.tier,
        "tool_call_format": fp.capabilities.tool_call_format,
        "effective_context_tokens": fp.capabilities.effective_context_tokens,
    }
    transcript = TranscriptWriter(session_dir, fp_summary, fp.capabilities.tier)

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
        from prompt_toolkit.application import Application
        from prompt_toolkit.buffer import Buffer
        from prompt_toolkit.formatted_text import FormattedText as _FT
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
        from prompt_toolkit.key_binding.defaults import load_key_bindings
        from prompt_toolkit.layout import Layout
        from prompt_toolkit.layout.containers import HSplit, ScrollOffsets, VSplit, Window
        from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
        from prompt_toolkit.layout.processors import BeforeInput
        from prompt_toolkit.shortcuts import PromptSession

        kb = KeyBindings()

        @kb.add("c-c")
        def _ctrl_c(event: Any) -> None:
            raise KeyboardInterrupt

        @kb.add("s-tab")
        def _toggle_mode(event: Any) -> None:
            session.mode = "plan" if session.mode != "plan" else "edit"
            event.app.invalidate()

        @kb.add("c-l")
        def _clear_screen(event: Any) -> None:
            event.app.renderer.clear()

        def _mode_color() -> str:
            if session.mode == "edit":
                return "fg:#e07a30"
            if session.mode in ("plan", "execute"):
                return "fg:#4a9eff"
            return "fg:#666666"

        def _top_label() -> str:
            if session.mode == "edit":
                return " ✎ edit (shift+tab to switch mode) "
            if session.mode == "plan":
                return " ⏸ plan (shift+tab to switch mode) "
            if session.mode == "execute" and session.plan_steps:
                return f" ▶ {session.active_plan_step + 1}/{len(session.plan_steps)} "
            return " codii (shift+tab to switch mode) "

        # Single-keypress confirmation session
        _confirm_kb = KeyBindings()

        @_confirm_kb.add("y")
        @_confirm_kb.add("Y")
        @_confirm_kb.add("enter")
        def _ck_yes(event: Any) -> None:
            event.app.exit(result="y")

        @_confirm_kb.add("n")
        @_confirm_kb.add("N")
        @_confirm_kb.add("escape")
        @_confirm_kb.add("c-c")
        def _ck_no(event: Any) -> None:
            event.app.exit(result="n")

        confirm_session_obj: PromptSession[str] = PromptSession(key_bindings=_confirm_kb)

        _prompt_history = InMemoryHistory()
        _simple_ps: PromptSession[str] = PromptSession()

        async def _main_prompt() -> str:
            """Custom HSplit: top bar | auto-height scrollable input | bottom bar."""
            # multiline=True: up/down navigate visual lines; paste lands fully in buffer.
            buf = Buffer(history=_prompt_history, multiline=True)

            buf_control = BufferControl(
                buffer=buf,
                input_processors=[BeforeInput("❯ ")],
                focusable=True,
            )

            def _input_height() -> int:
                """Natural content height capped at terminal rows-2."""
                try:
                    from prompt_toolkit import get_app
                    _a = get_app()
                    rows, cols = _a.output.get_size().rows, _a.output.get_size().columns
                except Exception:
                    import shutil
                    _s = shutil.get_terminal_size()
                    rows, cols = _s.lines, _s.columns
                max_h = max(1, rows - 2)
                try:
                    ph = buf_control.preferred_height(
                        cols, max_h, wrap_lines=True, get_line_prefix=None
                    )
                except TypeError:
                    try:
                        ph = buf_control.preferred_height(cols, max_h)
                    except Exception:
                        ph = None
                return min(max(1, ph if ph is not None else 1), max_h)

            _submit_kb = KeyBindings()

            # eager=True fires before load_key_bindings()'s "insert newline" handler,
            # so Enter submits even though the buffer is in multiline mode.
            @_submit_kb.add("enter", eager=True)
            def _submit(event: Any) -> None:
                if buf.text.strip():
                    _prompt_history.append_string(buf.text)
                event.app.exit()

            # Ctrl-D: exit when buffer empty (standard shell behaviour), else delete char.
            @_submit_kb.add("c-d", eager=True)
            def _eof(event: Any) -> None:
                if not buf.text:
                    raise EOFError
                event.current_buffer.delete(count=1)

            input_win = Window(
                content=buf_control,
                wrap_lines=True,
                height=_input_height,
                scroll_offsets=ScrollOffsets(top=2, bottom=2),
            )
            # Separators use Window(char="─") so prompt_toolkit fills them to
            # the exact allocated width automatically — no manual shutil/cols
            # arithmetic, no Unicode-width miscounting, no resize artifacts.
            # The top bar is a VSplit: 4 fixed dashes | mode label | fill dashes.
            top_bar = VSplit([
                Window(width=4, char="─", style=_mode_color),
                Window(
                    content=FormattedTextControl(_top_label, focusable=False),
                    dont_extend_width=True,
                    style=_mode_color,
                ),
                Window(char="─", style=_mode_color),
            ], height=1)
            bottom_bar = Window(char="─", height=1, style=_mode_color)
            layout = Layout(
                HSplit([top_bar, input_win, bottom_bar]),
                focused_element=input_win,
            )
            all_kb = merge_key_bindings([load_key_bindings(), kb, _submit_kb])
            app: Application[None] = Application(
                layout=layout,
                key_bindings=all_kb,
                erase_when_done=True,
                full_screen=False,
            )
            await app.run_async()
            return buf.text

        # ── Nested session functions (closures over outer scope) ───────────────

        def _adapt_scaffolding(new_tier: int) -> None:
            """Rebuild scaffolding/tools/prompt/parser for new_tier in-place."""
            nonlocal scaffolding, tools, tool_defs, system_prompt, parser
            fp_copy = fp.model_copy(deep=True)
            fp_copy.user_overrides["tier"] = new_tier
            scaffolding = select_scaffolding(fp_copy, backend=fp.backend)
            tools = _select_tools(scaffolding)
            tool_defs = _build_tool_defs(tools) if scaffolding.tool_format == "native_json" else None
            system_prompt = _build_system_prompt(scaffolding, tools, ledger)
            parser = get_parser(scaffolding.parser_key)

        async def _run_taor_turn(task: str) -> None:
            """Execute one TAOR cycle for the given task string."""
            nonlocal scaffolding, tools, tool_defs, system_prompt, parser
            session.add_message(RequestMessage(role="user", content=task))
            session.turn_count += 1
            turn_tool_names: list[str] = []
            reprompt_count = 0
            _turn_malformed = False

            while True:
                messages = [RequestMessage(role="system", content=system_prompt)]

                injection = session.consume_injections()
                history = list(session.history)
                if injection and history:
                    history[-1] = RequestMessage(
                        role=history[-1].role,
                        content=injection + "\n\n" + history[-1].content,
                    )
                messages.extend(history)

                status_text = ["thinking..."]
                streamed_text: list[str] = []
                think_delim = fp.capabilities.reasoning_support.delimiter

                from rich.spinner import Spinner as _Spinner
                with Live(
                    _Spinner("dots", text="thinking…", style="dim"),
                    console=console,
                    refresh_per_second=16,
                ) as live:
                    try:
                        text, raw_tool_calls = await _collect_response(
                            adapter, messages, tool_defs, status_text,
                            streamed_text=streamed_text,
                            live=live,
                            think_delimiter=think_delim,
                        )
                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        console.print(f"[red]Connection error: {e}[/red]")
                        break

                transcript.write_event("response_complete", {
                    "text": text[:2000],
                    "tool_call_count": len(raw_tool_calls),
                })

                parsed_calls: list[ParsedToolCall] = []
                repair_failed = False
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
                    raw_parsed = parser.parse(text, tool_defs or [])
                    repair_failed = any(c.name == "__repair_failed__" for c in raw_parsed)
                    parsed_calls = [c for c in raw_parsed if c.name != "__repair_failed__"]
                    _seen: set[tuple[str, frozenset]] = set()
                    _deduped: list[ParsedToolCall] = []
                    for _c in parsed_calls:
                        _key = (_c.name, frozenset(
                            (k, v) for k, v in _c.arguments.items()
                            if isinstance(v, (str, int, float, bool))
                        ))
                        if _key not in _seen:
                            _seen.add(_key)
                            _deduped.append(_c)
                    parsed_calls = _deduped

                    if parsed_calls:
                        decision_logger.log("parser_dispatch", {
                            "method": "text_parse",
                            "parser": scaffolding.parser_key,
                            "count": len(parsed_calls),
                        })
                    elif repair_failed:
                        _turn_malformed = True
                        decision_logger.log("repair", {
                            "type": "all_strategies_failed",
                            "parser": scaffolding.parser_key,
                            "snippet": text[:120],
                        })

                if not parsed_calls:
                    needs_reprompt = (
                        (_looks_like_tool_description(text) or repair_failed)
                        and reprompt_count < 2
                    )
                    if needs_reprompt:
                        _turn_malformed = True
                        reprompt_count += 1
                        reprompt_type = "parse_failure" if repair_failed else "tool_description_without_call"
                        decision_logger.log("repair", {
                            "type": reprompt_type,
                            "reprompt": reprompt_count,
                            "snippet": text[:120],
                        })
                        if reprompt_count >= 2:
                            format_hint = (
                                "Your tool call could not be parsed after multiple attempts. "
                                "You MUST use this EXACT XML format — no other format will work:\n"
                                "<tool name=\"read_file\">\n"
                                "<parameter name=\"path\">src/main.py</parameter>\n"
                                "</tool>\n\n"
                                "<tool name=\"write_file\">\n"
                                "<parameter name=\"path\">output.py</parameter>\n"
                                "<parameter name=\"content\">print('hello')</parameter>\n"
                                "</tool>\n\n"
                                "<tool name=\"bash\">\n"
                                "<parameter name=\"command\">python -m pytest</parameter>\n"
                                "</tool>\n"
                                f"Available tools: {', '.join(sorted(tool_map.keys()))}"
                            )
                        else:
                            format_hint = (
                                "You described using a tool but did not call it in a parseable format. "
                                "Use this exact XML format:\n"
                                "<tool name=\"write_file\">\n"
                                "<parameter name=\"path\">hello.py</parameter>\n"
                                "<parameter name=\"content\">print(\"Hello World\")</parameter>\n"
                                "</tool>"
                            )
                        session.add_message(RequestMessage(role="assistant", content=text))
                        session.add_message(RequestMessage(role="user", content=format_hint))
                        continue
                    session.add_message(RequestMessage(role="assistant", content=text))
                    break

                session.add_message(RequestMessage(role="assistant", content=text))

                tool_results_content: list[str] = []
                for call in parsed_calls:
                    turn_tool_names.append(call.name)
                    status_text[0] = f"running {call.name}..."
                    _path_arg = call.arguments.get("path", "")
                    _cmd_arg = call.arguments.get("command", "")
                    _short = _path_arg or (_cmd_arg[:40] if _cmd_arg else "")
                    _call_display = f"{call.name}({_short})" if _short else call.name

                    console.print(f"  [dim]→ {_call_display}[/dim]")

                    transcript.write_event("tool_call", {
                        "name": call.name,
                        "arguments": call.arguments,
                        "call_id": call.id,
                    })

                    result = await _execute_tool(
                        call, tool_map, session, decision_logger, circuit_breaker,
                        status_text, confirm_session_obj,
                        adapter=adapter, scaffolding=scaffolding,
                    )

                    transcript.write_event("tool_result", {
                        "call_id": call.id,
                        "success": result.success,
                        "output": (result.output or "")[:500],
                        "error": result.error,
                    })

                    if result.success:
                        _res = {
                            "write_file": f"Written: {_path_arg}",
                            "read_file": f"Read: {_path_arg} ({(result.output or '').count(chr(10)) + 1} lines)",
                            "list_dir": f"Listed: {_path_arg} ({len((result.output or '').splitlines())} entries)",
                            "bash": "Exit 0",
                        }.get(call.name, (result.output or "").strip()[:50].replace("\n", " "))
                        console.print(f"  [green]✓[/green] [dim]{_res}[/dim]")
                        if call.name == "write_file":
                            raw_p = call.arguments.get("path")
                            if raw_p:
                                resolved_p = (session.workspace / raw_p).resolve()
                                session.record_read(resolved_p)
                                session.recent_writes.append(resolved_p)
                            session.add_injection(
                                "File written successfully. The task is complete. "
                                "Do not write this file again. "
                                "Respond with a brief confirmation and stop."
                            )
                    else:
                        err_preview = (result.error or "")[:60]
                        console.print(f"  [red]✗[/red] [dim]{err_preview}[/dim]")

                    tool_results_content.append(
                        f"Tool: {call.name}\nResult: {'OK' if result.success else 'ERROR'}\n"
                        f"{result.output or result.error or ''}"
                    )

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

                    empty_msg = check_empty_read(call, result)
                    if empty_msg:
                        session.add_injection(empty_msg)
                        decision_logger.log("intervention", {"archetype": 2, "path": call.arguments.get("path")})

                session.add_message(RequestMessage(
                    role="tool",
                    content="\n\n---\n\n".join(tool_results_content),
                ))

                if check_context_pollution(session, turn_tool_names, None):
                    session.add_injection(build_reground_injection("the current task"))
                    decision_logger.log("intervention", {"archetype": 3})

                if _is_done(text, parsed_calls):
                    if session.auto_mode:
                        await _auto_verify(session, tool_map, decision_logger)
                    break

            # ── Tier adaptation after each TAOR turn ──────────────────────────
            if _turn_malformed:
                session.consecutive_clean_calls = 0
                session.consecutive_malformed_calls += 1
                if session.consecutive_malformed_calls >= 3 and scaffolding.tier < 3:
                    old_tier = scaffolding.tier
                    _adapt_scaffolding(old_tier + 1)
                    session.consecutive_malformed_calls = 0
                    decision_logger.log("tier_adapt", {"event": "demote", "from": old_tier, "to": scaffolding.tier})
                    console.print(f"[dim]Scaffolding demoted to tier {scaffolding.tier} after repeated parse failures.[/dim]")
            else:
                session.consecutive_malformed_calls = 0
                session.consecutive_clean_calls += 1
                if (
                    session.consecutive_clean_calls >= 20
                    and not session.tier_promoted_this_session
                    and scaffolding.tier > 1
                ):
                    old_tier = scaffolding.tier
                    _adapt_scaffolding(old_tier - 1)
                    session.consecutive_clean_calls = 0
                    session.tier_promoted_this_session = True
                    decision_logger.log("tier_adapt", {"event": "promote", "from": old_tier, "to": scaffolding.tier})
                    console.print(f"[dim]Scaffolding promoted to tier {scaffolding.tier} after sustained clean calls.[/dim]")

        async def _run_plan_mode(user_input: str) -> None:
            """Generate plan, show panel, await keyboard approval, create todos, switch to execute."""
            raw = user_input.lstrip("/plan").strip() or user_input
            console.print("[dim]Generating plan…[/dim]")
            steps = await _generate_plan(adapter, raw, system_prompt)
            if not steps:
                console.print("[red]Could not generate a plan. Describe the task differently.[/red]")
                return

            # Single-step: skip approval UI, execute directly
            if len(steps) == 1:
                console.print("[dim]Single-step task — executing directly.[/dim]")
                session.plan_steps = steps
                session.plan_step_status = ["active"]
                session.active_plan_step = 0
                session.plan_todo_ids = [""]
                session.mode = "execute"
                return

            plan_path = session.session_dir / "plan.md"
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            _write_plan_to_disk(steps, plan_path)

            while True:
                _render_plan_panel(steps, ["pending"] * len(steps), title="Generated Plan")
                action = await _ask_plan_approval()

                if action == "approve":
                    console.print("[dim]Approved.[/dim]")
                    break

                elif action == "reject":
                    console.print("[dim]Plan rejected. Enter a new task:[/dim]")
                    return

                elif action == "edit":
                    console.print("[dim]Entering edit mode — describe your changes:[/dim]")
                    mod_request = ""
                    while not mod_request:
                        try:
                            mod_request = (
                                await _simple_ps.prompt_async("  modification › ")
                            ).strip()
                        except (KeyboardInterrupt, EOFError):
                            break
                        if not mod_request:
                            console.print("[dim]Describe your changes (cannot be empty):[/dim]")
                    if not mod_request:
                        continue  # Ctrl+C during edit — re-show approval UI
                    console.print("[dim]Revising plan…[/dim]")
                    revised = await _generate_revised_plan(adapter, steps, mod_request)
                    if not revised:
                        console.print("[red]Could not revise the plan.[/red]")
                        continue
                    if _plans_identical(revised, steps):
                        console.print("[dim]Plan unchanged. Approve, edit again, or reject?[/dim]")
                        continue
                    steps = revised
                    _write_plan_to_disk(steps, plan_path)

            session.plan_steps = steps
            session.plan_step_status = ["pending"] * len(steps)
            session.active_plan_step = 0
            if steps:
                session.plan_step_status[0] = "active"

            todo_tool = tool_map.get("todo")
            session.plan_todo_ids = []
            if todo_tool:
                for step in steps:
                    r = await todo_tool.execute({"action": "add", "description": step}, workspace)
                    m = re.search(
                        r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
                        r.output or "",
                    )
                    session.plan_todo_ids.append(m.group() if m else "")
            else:
                session.plan_todo_ids = [""] * len(steps)

            decision_logger.log("tool_surface", {"event": "plan_approved", "steps": len(steps)})
            session.mode = "execute"
            console.print("[dim]Plan approved — press Enter to execute each step.[/dim]")
            _render_plan_panel(session.plan_steps, session.plan_step_status, "Approved Plan")

        async def _run_execute_step() -> None:
            """Run the active plan step, advance progress, sync todos."""
            idx = session.active_plan_step
            if idx >= len(session.plan_steps):
                console.print("[dim]All steps complete. Returning to auto mode.[/dim]")
                session.mode = "auto"
                return

            step_desc = session.plan_steps[idx]
            total = len(session.plan_steps)
            session.plan_step_status[idx] = "active"
            _render_plan_panel(session.plan_steps, session.plan_step_status, f"Step {idx + 1}")

            action = await _ask_step_action(idx + 1, total)
            if action == "quit":
                console.print("[dim]Exiting plan execution.[/dim]")
                session.mode = "auto"
                return
            if action == "skip":
                session.plan_step_status[idx] = "completed"
                session.active_plan_step = idx + 1
                nxt = session.active_plan_step
                if nxt < len(session.plan_steps):
                    session.plan_step_status[nxt] = "active"
                _render_plan_panel(session.plan_steps, session.plan_step_status)
                return

            await _run_taor_turn(f"Execute this step: {step_desc}")

            session.plan_step_status[idx] = "completed"
            session.active_plan_step = idx + 1

            todo_tool = tool_map.get("todo")
            if todo_tool and idx < len(session.plan_todo_ids) and session.plan_todo_ids[idx]:
                await todo_tool.execute(
                    {"action": "complete", "id": session.plan_todo_ids[idx]}, workspace
                )

            nxt = session.active_plan_step
            if nxt < len(session.plan_steps):
                session.plan_step_status[nxt] = "active"

            _render_plan_panel(session.plan_steps, session.plan_step_status)

        async def _plan_edit_flow() -> None:
            """Re-open plan editor; sync todos for any added steps."""
            if not session.plan_steps:
                console.print("[dim]No active plan to edit.[/dim]")
                return
            new_steps = await _edit_steps_inline(session.plan_steps, _simple_ps)
            old_status = list(session.plan_step_status)
            session.plan_steps = new_steps
            session.plan_step_status = [
                old_status[i] if i < len(old_status) else "pending"
                for i in range(len(new_steps))
            ]
            plan_path = session.session_dir / "plan.md"
            _write_plan_to_disk(new_steps, plan_path)
            todo_tool = tool_map.get("todo")
            while len(session.plan_todo_ids) < len(new_steps) and todo_tool:
                i = len(session.plan_todo_ids)
                r = await todo_tool.execute({"action": "add", "description": new_steps[i]}, workspace)
                m = re.search(
                    r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
                    r.output or "",
                )
                session.plan_todo_ids.append(m.group() if m else "")
            _render_plan_panel(session.plan_steps, session.plan_step_status, "Updated Plan")

        # ── Outer session loop ──────────────────────────────────────────────────

        while True:
            try:
                console.print()
                user_input = await _main_prompt()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Exiting session.[/dim]")
                break

            stripped = user_input.strip()
            if not stripped:
                continue

            # Slash commands (mode-agnostic)
            if stripped.lower() in ("/exit", "/quit", "exit", "quit"):
                console.print("[dim]Goodbye.[/dim]")
                break
            if stripped == "/auto":
                session.auto_mode = not session.auto_mode
                console.print(f"[dim]Auto-approval {'enabled' if session.auto_mode else 'disabled'}.[/dim]")
                continue
            if stripped == "/plan":
                session.mode = "plan"
                console.print("[dim]Plan mode active. Type your task.[/dim]")
                continue
            if stripped == "/plan edit":
                await _plan_edit_flow()
                continue
            if stripped == "/edit":
                session.mode = "edit"
                console.print("[dim]Edit mode. Mention a file in your next message to set scope.[/dim]")
                continue
            if stripped == "/scope":
                if session.edit_scope:
                    console.print("[dim]Edit scope:[/dim]")
                    for _sp in session.edit_scope:
                        try:
                            console.print(f"  [cyan]{_sp.relative_to(workspace)}[/cyan]")
                        except ValueError:
                            console.print(f"  [cyan]{_sp}[/cyan]")
                else:
                    console.print("[dim]No edit scope set.[/dim]")
                continue

            transcript.write_event("user_message", {"content": stripped})
            # Submit echo: print mode-colored styled block (Application erases its own area)
            if session.mode == "edit":
                _echo_color = "#e07a30"
                _echo_prefix = "✎ edit"
            elif session.mode in ("plan", "execute"):
                _echo_color = "#4a9eff"
                _echo_prefix = "⏸ plan"
            else:
                _echo_color = "#888888"
                _echo_prefix = "❯"
            import rich.box as _rich_box
            _echo_text = stripped[:200] + ("…" if len(stripped) > 200 else "")
            console.print(
                Panel(
                    f"[white]{_echo_text}[/white]",
                    border_style=_echo_color,
                    title=f"[bold {_echo_color}]{_echo_prefix}[/bold {_echo_color}]",
                    title_align="left",
                    padding=(0, 1),
                    box=_rich_box.ROUNDED,
                )
            )
            console.print()

            # Mode dispatch
            if session.mode == "plan" or _should_plan(stripped):
                session.mode = "plan"
                await _run_plan_mode(stripped)

            elif session.mode == "execute":
                await _run_execute_step()

            else:
                # auto or edit: full free-form TAOR
                if session.mode == "edit":
                    scope = _extract_edit_scope(stripped, workspace)
                    if scope:
                        session.edit_scope = scope
                        names = ", ".join(p.name for p in scope)
                        console.print(f"[dim]Edit scope: {names}[/dim]")
                await _run_taor_turn(stripped)

            # Auto-compact check after each turn
            effective_ctx = fp.capabilities.effective_context_tokens
            if effective_ctx >= 1000 and session.compaction_cooldown <= 0:
                current_tokens = _history_tokens(session.history)
                if current_tokens >= int(effective_ctx * 0.75):
                    console.print("[dim]compacting context...[/dim]")
                    await _compact_context(session, adapter, decision_logger, system_prompt)
            if session.compaction_cooldown > 0:
                session.compaction_cooldown -= 1

    except KeyboardInterrupt:
        console.print("\n[dim]Session ended.[/dim]")
    finally:
        transcript.write_event("session_end", {"reason": "user_quit"})
        transcript.close()
