"""Session state for a single TAOR loop session."""
from __future__ import annotations

import uuid
from pathlib import Path

from codii.connection.base import RequestMessage


class Session:
    def __init__(
        self,
        workspace: Path,
        session_id: str | None = None,
        auto_mode: bool = False,
        is_subagent: bool = False,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.workspace = workspace
        self.turn_count = 0
        self.history: list[RequestMessage] = []
        self.reads_this_session: set[Path] = set()  # for archetype 1 detection
        self.feature_ledger: str = ""
        self.pending_injections: list[str] = []  # archetype corrections to prepend next turn
        self.auto_mode: bool = auto_mode  # skip confirmation prompts when True
        self.is_subagent: bool = is_subagent  # prevents subagent recursion
        self.compaction_cooldown: int = 0  # turns remaining before compaction re-enables
        self.recent_writes: list[Path] = []  # for auto-mode self-verification
        # Mode system
        self.mode: str = "auto"  # "auto" | "plan" | "execute" | "edit"
        # Plan execution state
        self.plan_steps: list[str] = []
        self.plan_step_status: list[str] = []  # "pending" | "active" | "completed"
        self.active_plan_step: int = 0
        self.plan_todo_ids: list[str] = []  # parallel todo UUIDs per plan step
        # Edit mode scope
        self.edit_scope: set[Path] = set()
        # Tier adaptation tracking
        self.consecutive_clean_calls: int = 0
        self.consecutive_malformed_calls: int = 0
        self.tier_promoted_this_session: bool = False

    @property
    def session_dir(self) -> Path:
        from codii.config import config_dir
        return config_dir() / "sessions" / self.session_id

    def record_read(self, path: Path) -> None:
        self.reads_this_session.add(path.resolve())

    def add_message(self, msg: RequestMessage) -> None:
        self.history.append(msg)

    def add_injection(self, text: str) -> None:
        self.pending_injections.append(text)

    def consume_injections(self) -> str | None:
        """Return pending injection text and clear it, or None if empty."""
        if not self.pending_injections:
            return None
        combined = "\n\n".join(self.pending_injections)
        self.pending_injections.clear()
        return combined
