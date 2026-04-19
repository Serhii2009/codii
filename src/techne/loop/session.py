"""Session state for a single TAOR loop session."""
from __future__ import annotations

import uuid
from pathlib import Path

from techne.connection.base import RequestMessage


class Session:
    def __init__(self, workspace: Path, session_id: str | None = None) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.workspace = workspace
        self.turn_count = 0
        self.history: list[RequestMessage] = []
        self.reads_this_session: set[Path] = set()  # for archetype 1 detection
        self.feature_ledger: str = ""
        self.pending_injections: list[str] = []  # archetype corrections to prepend next turn

    @property
    def session_dir(self) -> Path:
        from techne.config import config_dir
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
