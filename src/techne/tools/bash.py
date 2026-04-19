"""bash tool — run shell commands with timeout."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

from techne.connection.base import ToolDefinition
from techne.tools.base import ToolResult, timed_result

_DEFAULT_TIMEOUT = 30
_MAX_TIMEOUT = 300
_PYTHON_SCRIPT_RE = re.compile(r"python(?:3)?\s+([\w./\\-]+\.py)", re.IGNORECASE)


def _looks_interactive(command: str, workspace: Path) -> bool:
    """True if command runs a Python script that contains input() calls."""
    m = _PYTHON_SCRIPT_RE.match(command.strip())
    if not m:
        return False
    try:
        return "input(" in (workspace / m.group(1)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
_MAX_OUTPUT = 32_000


class BashTool:
    name = "bash"
    description = "Run a shell command in the workspace directory. Returns stdout and stderr."

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to run.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": f"Timeout in seconds (default {_DEFAULT_TIMEOUT}, max {_MAX_TIMEOUT}).",
                    },
                },
                "required": ["command"],
            },
        )

    @timed_result
    async def execute(self, arguments: dict[str, Any], workspace: Path) -> ToolResult:
        command = arguments.get("command", "")
        timeout = min(int(arguments.get("timeout", _DEFAULT_TIMEOUT)), _MAX_TIMEOUT)

        if not command.strip():
            return ToolResult(success=False, output="", error="No command provided.")

        # Windows compatibility: cat is not available; type is the equivalent
        if sys.platform == "win32" and command.lstrip().startswith("cat "):
            command = "type " + command.lstrip()[4:]

        if _looks_interactive(command, workspace):
            return ToolResult(
                success=False, output="",
                error=(
                    "Warning: this command appears to be an interactive program that requires "
                    "user input. It will time out if run non-interactively. "
                    "To verify the file was created correctly, use read_file instead of running it. "
                    "To test it manually, open a separate terminal."
                ),
            )

        if sys.platform == "win32":
            proc = await asyncio.create_subprocess_exec(
                "cmd", "/c", command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(workspace),
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                "sh", "-c", command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(workspace),
            )

        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return ToolResult(
                success=False,
                output="",
                error=f"Command timed out after {timeout}s.",
            )

        output = stdout.decode("utf-8", errors="replace")
        if len(output) > _MAX_OUTPUT:
            output = output[:_MAX_OUTPUT] + f"\n... (truncated at {_MAX_OUTPUT} chars)"

        success = proc.returncode == 0
        return ToolResult(
            success=success,
            output=output,
            error=None if success else f"Exit code: {proc.returncode}",
        )
