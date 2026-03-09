"""In-memory state store for managing multiple inference sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4
from typing import Any

from app.session import InferenceSession
from core.cluster_analysis import build_multi_prompt_analysis
from core.model import TransformerModel


@dataclass
class SessionStateStore:
    """Simple registry of active inference sessions."""

    sessions: dict[str, InferenceSession] = field(default_factory=dict)

    def create_session(self, model: TransformerModel, input_text: str = "") -> tuple[str, InferenceSession]:
        """Create a new session, optionally initialized with input text."""

        session_id = str(uuid4())
        session = InferenceSession(model=model)
        if input_text:
            session.start(input_text)

        self.sessions[session_id] = session
        return session_id, session

    def get_session(self, session_id: str) -> InferenceSession:
        """Get a session by id."""

        if session_id not in self.sessions:
            raise KeyError(f"Session {session_id!r} was not found")
        return self.sessions[session_id]

    def remove_session(self, session_id: str) -> None:
        """Remove a session if it exists."""

        self.sessions.pop(session_id, None)

    def list_session_ids(self) -> list[str]:
        """Return all known session IDs."""

        return list(self.sessions.keys())

    def save_session(self, session_id: str, file_path: str) -> None:
        """Persist a managed session to disk."""

        session = self.get_session(session_id)
        session.save_to_file(file_path)

    def load_session(self, model: TransformerModel, file_path: str) -> tuple[str, InferenceSession]:
        """Load a session from disk and register it in the store."""

        session_id, session = self.create_session(model=model)
        session.load_from_file(file_path)
        return session_id, session

    def build_cluster_comparison(
        self,
        session_ids: list[str],
        selected_stages: list[str] | None = None,
        selected_token_index: int = 0,
    ) -> dict[str, Any]:
        """Build comparison-ready cluster payload across multiple sessions/prompts."""

        prompts: list[dict[str, Any]] = []
        for session_id in session_ids:
            session = self.get_session(session_id)
            stage_vectors = session.latest_stage_vectors()
            if not stage_vectors:
                continue
            prompts.append(
                {
                    "prompt_id": session_id,
                    "tokens": session.latest_tokens(),
                    "stage_vectors": stage_vectors,
                }
            )

        return build_multi_prompt_analysis(
            prompts=prompts,
            selected_stages=selected_stages,
            selected_token_index=selected_token_index,
        )
