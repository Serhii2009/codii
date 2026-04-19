"""edit_file tool — apply unified diff with custom applier."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from techne.connection.base import ToolDefinition
from techne.tools.base import ToolResult, timed_result


# ── Unified diff applier ──────────────────────────────────────────────────────

def _unescape(s: str) -> str:
    """Convert literal \\n \\t \\r to real characters when no real newlines are present."""
    if '\n' not in s and '\\n' in s:
        return s.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r')
    return s


@dataclass
class Hunk:
    old_start: int  # 1-based
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]  # lines with leading ' ', '+', '-' (no newlines)


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_hunks(diff_text: str) -> list[Hunk]:
    hunks: list[Hunk] = []
    current: Hunk | None = None

    for raw_line in diff_text.splitlines():
        m = _HUNK_HEADER.match(raw_line)
        if m:
            if current is not None:
                hunks.append(current)
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            current = Hunk(old_start, old_count, new_start, new_count, [])
            continue

        if current is None:
            continue

        if raw_line.startswith((" ", "+", "-")):
            current.lines.append(raw_line)
        # skip --- / +++ header lines and \No newline at end of file

    if current is not None:
        hunks.append(current)

    return hunks


def apply_diff(original: str, diff_text: str) -> tuple[str, str | None]:
    """
    Apply a unified diff to original text.
    Returns (new_text, None) on success, or ("", error_message) on failure.
    """
    hunks = _parse_hunks(diff_text)
    if not hunks:
        return original, "No hunks found in diff."

    file_lines = original.splitlines(keepends=True)
    # Ensure each line has a trailing newline for consistent comparison
    result: list[str] = list(file_lines)

    # Apply hunks in reverse order so line indices stay valid
    for hunk in reversed(hunks):
        old_start = hunk.old_start - 1  # convert to 0-based

        # Collect expected minus/context lines from hunk
        expected_old: list[str] = []
        for ln in hunk.lines:
            if ln.startswith(" ") or ln.startswith("-"):
                text = ln[1:]
                if not text.endswith("\n"):
                    text += "\n"
                expected_old.append(text)

        # Verify minus-lines match file content before applying
        actual_segment = result[old_start : old_start + len(expected_old)]
        for i, (exp, act) in enumerate(zip(expected_old, actual_segment)):
            if exp.rstrip("\n") != act.rstrip("\n"):
                return (
                    "",
                    f"Hunk mismatch at line {old_start + i + 1}: "
                    f"expected {exp!r}, found {act!r}",
                )

        # Build replacement lines from context (+) lines
        new_lines: list[str] = []
        for ln in hunk.lines:
            if ln.startswith(" ") or ln.startswith("+"):
                text = ln[1:]
                if not text.endswith("\n"):
                    text += "\n"
                new_lines.append(text)

        result[old_start : old_start + len(expected_old)] = new_lines

    return "".join(result), None


def _build_correction_error(raw_path: str, original: str, added_lines: list[str]) -> str:
    """Return an error with a concrete correct-diff example for the model to retry with."""
    file_lines = original.splitlines()
    n = len(file_lines)
    ctx_count = min(2, n)
    ctx_start = max(1, n - ctx_count + 1)
    example: list[str] = [f"--- {raw_path}", f"+++ {raw_path}"]
    example.append(f"@@ -{ctx_start},{ctx_count} +{ctx_start},{ctx_count + len(added_lines)} @@")
    for line in file_lines[-ctx_count:]:
        example.append(f" {line}")
    for line in added_lines:
        example.append(f"+{line}")
    quoted = ", ".join(f"'{ln}'" for ln in added_lines[:2])
    return (
        f"The diff format is incorrect. To add {quoted} to {raw_path}, "
        f"the correct diff is:\n" + "\n".join(example) + "\n\n"
        "Lines without + or - are context lines (unchanged). "
        "Lines with + are new lines to insert. "
        "Lines with - are lines to remove. "
        "Do not put + on lines that already exist in the file."
    )


# ── Tool ─────────────────────────────────────────────────────────────────────


class EditFileTool:
    name = "edit_file"
    description = (
        "Apply a unified diff patch to a file. "
        "The diff must use the standard unified diff format (--- / +++ / @@ headers)."
    )

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to workspace root.",
                    },
                    "diff": {
                        "type": "string",
                        "description": "Unified diff to apply.",
                    },
                },
                "required": ["path", "diff"],
            },
        )

    @timed_result
    async def execute(self, arguments: dict[str, Any], workspace: Path) -> ToolResult:
        raw_path = arguments.get("path", "")
        diff_text = _unescape(arguments.get("diff", ""))
        target = (workspace / raw_path).resolve()

        try:
            target.relative_to(workspace.resolve())
        except ValueError:
            return ToolResult(
                success=False, output="", error=f"Path '{raw_path}' is outside the workspace."
            )

        if not target.exists():
            return ToolResult(success=False, output="", error=f"File not found: {raw_path}")

        try:
            original = target.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return ToolResult(success=False, output="", error=str(e))

        # Detect "fake diff": model put + on lines but never used - or context lines.
        # A real unified diff always has context ( ) lines around changes.
        pre_hunks = _parse_hunks(diff_text)
        if pre_hunks:
            hunk_lines = [ln for h in pre_hunks for ln in h.lines]
            added = [ln[1:] for ln in hunk_lines if ln.startswith("+")]
            has_delete = any(ln.startswith("-") for ln in hunk_lines)
            has_context = any(ln.startswith(" ") for ln in hunk_lines)
            if added and not has_delete and not has_context:
                if len(added) == 1:
                    # Single new line with no context — treat as append
                    sep = "" if (not original or original.endswith("\n")) else "\n"
                    new_text = original + sep + added[0] + ("" if added[0].endswith("\n") else "\n")
                    try:
                        tmp = target.with_suffix(target.suffix + ".tmp")
                        tmp.write_text(new_text, encoding="utf-8")
                        tmp.replace(target)
                        return ToolResult(success=True, output=f"Appended to: {raw_path}")
                    except OSError as e:
                        return ToolResult(success=False, output="", error=str(e))
                else:
                    return ToolResult(
                        success=False, output="",
                        error=_build_correction_error(raw_path, original, added),
                    )

        new_content, err = apply_diff(original, diff_text)
        if err:
            # If diff covers >80% of the file, suggest write_file instead
            hunks = _parse_hunks(diff_text)
            old_lines = sum(
                1 for h in hunks for ln in h.lines if ln.startswith(("-", " "))
            )
            file_lines = len(original.splitlines()) or 1
            hint = (
                f" The diff touches {old_lines}/{file_lines} lines —"
                " consider using write_file to replace the whole file instead."
                if old_lines / file_lines > 0.8
                else ""
            )
            return ToolResult(success=False, output="", error=f"Patch failed: {err}{hint}")

        try:
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(new_content, encoding="utf-8")
            tmp.replace(target)
            return ToolResult(success=True, output=f"Edited: {raw_path}")
        except OSError as e:
            return ToolResult(success=False, output="", error=str(e))
