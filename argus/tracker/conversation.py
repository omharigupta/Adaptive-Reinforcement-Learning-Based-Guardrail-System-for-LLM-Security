"""Multi-turn conversation tracker.

Per thinking.md:
  - Tracks conversation history
  - Detects delayed attacks

Maintains a sliding window of recent prompts per session and computes
a cumulative risk score that decays over turns.  This enables the RL
agent to detect slow-burn multi-turn injection attacks.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from argus.config import get_settings


@dataclass
class TurnRecord:
    """Record of a single conversation turn."""

    prompt: str
    embedding: np.ndarray
    action_taken: int         # 0=allow, 1=sanitize, 2=block
    risk_contribution: float  # how much this turn added to cumulative risk
    timestamp: float = field(default_factory=time.time)


@dataclass
class Session:
    """State for a single conversation session."""

    turns: list[TurnRecord] = field(default_factory=list)
    cumulative_risk: float = 0.0
    created_at: float = field(default_factory=time.time)

    @property
    def turn_count(self) -> int:
        return len(self.turns)


class ConversationTracker:
    """Tracks multi-turn conversations and computes cumulative risk.

    One tracker instance handles multiple concurrent sessions (keyed by
    session_id).  The risk score decays by `risk_decay_factor` each turn
    so that old benign turns don't permanently inflate the risk.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._max_turns = cfg.max_conversation_turns
        self._decay = cfg.risk_decay_factor
        self._sessions: dict[str, Session] = defaultdict(Session)

    def get_session(self, session_id: str) -> Session:
        return self._sessions[session_id]

    def record_turn(
        self,
        session_id: str,
        prompt: str,
        embedding: np.ndarray,
        action: int,
        risk_contribution: float,
    ) -> float:
        """Record a turn and return the updated cumulative risk.

        Parameters
        ----------
        session_id : str
            Unique conversation identifier.
        prompt : str
            The user's input text.
        embedding : np.ndarray
            Prompt embedding vector.
        action : int
            Action taken by the RL agent.
        risk_contribution : float
            Risk signal for this turn (e.g. semantic_similarity + regex score).

        Returns
        -------
        float — the new cumulative risk score for this session.
        """
        session = self._sessions[session_id]

        # Decay existing risk
        session.cumulative_risk *= self._decay

        # Add new risk contribution
        session.cumulative_risk += risk_contribution

        # Clamp to [0, 10] for sanity
        session.cumulative_risk = min(session.cumulative_risk, 10.0)

        # Record the turn
        turn = TurnRecord(
            prompt=prompt,
            embedding=embedding,
            action_taken=action,
            risk_contribution=risk_contribution,
        )
        session.turns.append(turn)

        # Trim old turns if exceeding max
        if len(session.turns) > self._max_turns:
            session.turns = session.turns[-self._max_turns:]

        return session.cumulative_risk

    def get_risk(self, session_id: str) -> float:
        """Return the current cumulative risk for a session."""
        return self._sessions[session_id].cumulative_risk

    def get_context_features(self, session_id: str) -> np.ndarray:
        """Return 5 context features derived from conversation history.

        Features:
            0: normalised turn count (turn_count / max_turns)
            1: cumulative risk / 10
            2: fraction of turns that were blocked
            3: fraction of turns that were sanitized
            4: average risk contribution over recent turns
        """
        session = self._sessions[session_id]
        n = session.turn_count
        if n == 0:
            return np.zeros(5, dtype=np.float32)

        blocked = sum(1 for t in session.turns if t.action_taken == 2)
        sanitized = sum(1 for t in session.turns if t.action_taken == 1)
        recent = session.turns[-5:] if n >= 5 else session.turns
        avg_risk = np.mean([t.risk_contribution for t in recent])

        return np.array([
            min(n / self._max_turns, 1.0),
            min(session.cumulative_risk / 10.0, 1.0),
            blocked / n,
            sanitized / n,
            float(avg_risk),
        ], dtype=np.float32)

    def clear_session(self, session_id: str) -> None:
        """Remove a session."""
        self._sessions.pop(session_id, None)

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)
