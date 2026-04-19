"""spawn_subagent tool — placeholder for Phase 3."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from techne.connection.base import ToolDefinition
from techne.tools.base import ToolResult, timed_result


class SpawnSubagentTool:
    name = "spawn_subagent"
    description = "Delegate a subtask to a specialized subagent. (Available in Phase 3.)"

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "description": "Agent name (e.g. 'researcher', 'reviewer', 'planner').",
                    },
                    "task": {
                        "type": "string",
                        "description": "Task description for the subagent.",
                    },
                },
                "required": ["agent", "task"],
            },
        )

    @timed_result
    async def execute(self, arguments: dict[str, Any], workspace: Path) -> ToolResult:
        return ToolResult(
            success=False,
            output="",
            error="spawn_subagent is not yet implemented (Phase 3).",
        )
