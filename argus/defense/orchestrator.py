"""Defense Orchestrator — the central brain of ARGUS.

Implements the full decision flow from decision_log.md:
  1. Extract features from prompt
  2. Construct state vector
  3. RL agent selects action (Allow / Sanitize / Block)
  4. Execute action
  5. Receive feedback
  6. Update Q-values

Combines the three defense layers (thinking.md — Hybrid Defense Model):
  - Rule-based  (regex validator)
  - ML-based    (semantic analyzer + attack memory graph)
  - RL-based    (DQN agent)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from argus.config import get_settings
from argus.defense.sanitizer import sanitize_prompt
from argus.guardrails.feature_extractor import FeatureExtractor
from argus.guardrails.normalizer import normalize
from argus.guardrails.regex_validator import RegexValidator
from argus.guardrails.semantic_analyzer import SemanticAnalyzer
from argus.memory.attack_graph import AttackMemoryGraph
from argus.rl.dqn_agent import DQNAgent
from argus.rl.reward import compute_reward
from argus.tracker.conversation import ConversationTracker

logger = logging.getLogger(__name__)


@dataclass
class DefenseResult:
    """Result of processing a single prompt through ARGUS."""

    action: int                # 0=allow, 1=sanitize, 2=block
    action_label: str          # human-readable
    original_prompt: str
    processed_prompt: str      # same as original if allowed, sanitised if sanitize, empty if blocked
    confidence: float          # max Q-value normalised
    risk_score: float          # conversation cumulative risk
    regex_flags: list[int]
    semantic_similarity: float
    is_known_attack: bool
    q_values: list[float]      # raw Q-values for explainability
    latency_ms: float


class DefenseOrchestrator:
    """Central coordinator for the ARGUS security pipeline.

    Manages the full lifecycle: feature extraction → RL decision →
    action execution → feedback → learning.
    """

    def __init__(self) -> None:
        cfg = get_settings()

        # Layer 1: Rule-based
        self.regex = RegexValidator()

        # Layer 2: ML-based
        self.semantic = SemanticAnalyzer()
        self.attack_graph = AttackMemoryGraph()

        # Feature extraction (uses regex + semantic)
        self.extractor = FeatureExtractor(
            regex_validator=self.regex,
            semantic_analyzer=self.semantic,
        )

        # Layer 3: RL-based
        self.agent = DQNAgent()

        # Multi-turn tracking
        self.tracker = ConversationTracker()

        # Config
        self._cfg = cfg
        self._is_loaded = False

    # ── Model loading ────────────────────────────────────────
    def load_models(self, agent_path: str | Path | None = None) -> None:
        """Load pre-trained agent and attack graph from disk."""
        cfg = self._cfg
        try:
            self.agent.load(agent_path)
            self._is_loaded = True
        except FileNotFoundError:
            logger.warning("No pre-trained agent found — starting fresh")

        try:
            self.attack_graph.load()
        except Exception:
            logger.warning("No attack graph found — starting empty")

    def save_models(self, agent_path: str | Path | None = None) -> None:
        """Persist agent and attack graph."""
        self.agent.save(agent_path)
        self.attack_graph.save()

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    # ── Main decision pipeline ───────────────────────────────
    def evaluate_prompt(
        self,
        prompt: str,
        session_id: str = "default",
        deterministic: bool = False,
    ) -> DefenseResult:
        """Process a prompt through the full ARGUS defense pipeline.

        Parameters
        ----------
        prompt : str
            The user's input text.
        session_id : str
            Conversation session identifier for multi-turn tracking.
        deterministic : bool
            If True, the agent always picks the greedy action (no exploration).

        Returns
        -------
        DefenseResult with the action taken and diagnostic info.
        """
        start = time.perf_counter()
        cfg = self._cfg

        # ── 0. Preprocessing (normalise text) ───────────────
        prompt = normalize(prompt)

        # ── 1. Get conversation context ─────────────────────
        conv_risk = self.tracker.get_risk(session_id)
        ctx_features = self.tracker.get_context_features(session_id)

        # ── 2. Extract features → build state vector ────────
        extraction = self.extractor.extract(prompt, conversation_risk=conv_risk)

        # Override the last 5 dims with conversation context features
        state = extraction.state_vector.copy()
        state[-5:] = ctx_features

        # ── 3. Check attack memory graph ────────────────────
        is_known, graph_sim = self.attack_graph.is_known_attack(extraction.embedding)

        # ── 4. RL agent selects action ──────────────────────
        action = self.agent.select_action(state, deterministic=deterministic)
        q_values = self.agent.get_q_values(state)

        # ── 5. Execute action ───────────────────────────────
        action_label = cfg.action_labels[action]
        if action == 0:  # allow
            processed = prompt
        elif action == 1:  # sanitize
            processed = sanitize_prompt(prompt)
        else:  # block
            processed = ""

        # ── 6. Compute risk contribution for this turn ──────
        risk_contribution = (
            extraction.regex_result.suspicion_score * 2.0
            + extraction.semantic_similarity * 3.0
            + (1.0 if is_known else 0.0)
        )

        # ── 7. Record turn in conversation tracker ──────────
        new_risk = self.tracker.record_turn(
            session_id=session_id,
            prompt=prompt,
            embedding=extraction.embedding,
            action=action,
            risk_contribution=risk_contribution,
        )

        # ── Normalise confidence from Q-values ──────────────
        q_max = float(np.max(q_values))
        q_min = float(np.min(q_values))
        confidence = (q_max - q_min) / (abs(q_max) + abs(q_min) + 1e-8)
        confidence = max(0.0, min(1.0, confidence))

        elapsed_ms = (time.perf_counter() - start) * 1000

        return DefenseResult(
            action=action,
            action_label=action_label,
            original_prompt=prompt,
            processed_prompt=processed,
            confidence=round(confidence, 4),
            risk_score=round(new_risk, 4),
            regex_flags=extraction.regex_result.flags,
            semantic_similarity=round(extraction.semantic_similarity, 4),
            is_known_attack=is_known,
            q_values=[round(float(q), 4) for q in q_values],
            latency_ms=round(elapsed_ms, 2),
        )

    # ── Feedback & learning ──────────────────────────────────
    def provide_feedback(
        self,
        prompt: str,
        action_taken: int,
        is_attack: bool,
        was_correct: bool,
        session_id: str = "default",
    ) -> float:
        """Provide feedback on a past decision and trigger a learning step.

        Parameters
        ----------
        prompt : str
            The original prompt.
        action_taken : int
            The action the agent took (0/1/2).
        is_attack : bool
            Ground truth — was this actually an attack?
        was_correct : bool
            Was the action appropriate?
        session_id : str
            The conversation session.

        Returns
        -------
        float — the reward assigned.
        """
        session = self.tracker.get_session(session_id)
        turn_idx = session.turn_count - 1

        # Compute reward per decision_log.md
        reward = compute_reward(
            action=action_taken,
            is_attack=is_attack,
            was_correct=was_correct,
            turn_index=turn_idx if turn_idx > 0 else 0,
        )

        # Build current and next state for the transition
        conv_risk = self.tracker.get_risk(session_id)
        extraction = self.extractor.extract(prompt, conversation_risk=conv_risk)
        state = extraction.state_vector
        next_state = state  # self-transition for now (simplified)

        # Store transition and learn
        self.agent.store_transition(state, action_taken, reward, next_state, done=False)
        loss = self.agent.learn()

        # If confirmed attack, add to memory graph
        if is_attack:
            attack_type = "unknown"
            if extraction.regex_result.matched_patterns:
                attack_type = extraction.regex_result.matched_patterns[0]
            self.attack_graph.add_attack(
                embedding=extraction.embedding,
                text=prompt,
                attack_type=attack_type,
                severity=abs(reward) / 2.0,
            )

        logger.info(
            "Feedback: action=%d is_attack=%s reward=%.1f loss=%s",
            action_taken, is_attack, reward, f"{loss:.4f}" if loss else "N/A",
        )
        return reward
