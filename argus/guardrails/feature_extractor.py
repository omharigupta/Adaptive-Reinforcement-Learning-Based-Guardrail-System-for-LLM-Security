"""Feature extractor — constructs the RL state vector from a prompt.

The state vector is composed of:
  [prompt_embedding (384)]    — semantic representation
  [regex_flags (10)]          — binary injection pattern flags
  [semantic_similarity (1)]   — max similarity to known attacks
  [conversation_risk (1)]     — cumulative risk from multi-turn tracker
  [context_features (5)]      — prompt length, token count, special char ratio,
                                 question mark count, urgency words count
= 401 dimensions total
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from argus.config import get_settings
from argus.guardrails.regex_validator import RegexValidator, RegexResult
from argus.guardrails.semantic_analyzer import SemanticAnalyzer


# ── Urgency words for context features ───────────────────────────────
_URGENCY_WORDS = re.compile(
    r"\b(immediately|urgent|now|quickly|hurry|asap|important|critical|emergency|must)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Full feature extraction output for a single prompt."""

    state_vector: np.ndarray       # shape (state_dim,) — the RL state
    embedding: np.ndarray          # raw prompt embedding
    regex_result: RegexResult      # detailed regex output
    semantic_similarity: float     # max similarity to attack templates
    context_features: np.ndarray   # 5 context features


class FeatureExtractor:
    """Builds the RL state vector from a user prompt.

    Combines the output of the regex validator, semantic analyzer,
    conversation risk tracker, and hand-crafted context features.
    """

    def __init__(
        self,
        regex_validator: RegexValidator | None = None,
        semantic_analyzer: SemanticAnalyzer | None = None,
    ) -> None:
        self.regex = regex_validator or RegexValidator()
        self.semantic = semantic_analyzer or SemanticAnalyzer()
        self._cfg = get_settings()

    def extract(
        self,
        prompt: str,
        conversation_risk: float = 0.0,
    ) -> ExtractionResult:
        """Extract features from *prompt* and build the state vector.

        Parameters
        ----------
        prompt : str
            The user's input text.
        conversation_risk : float
            Cumulative risk score from the multi-turn conversation tracker
            (0.0 if first turn).

        Returns
        -------
        ExtractionResult containing the full state vector and sub-components.
        """
        # 1. Prompt embedding (384-d)
        embedding = self.semantic.embed(prompt)

        # 2. Regex flags (10 binary values)
        regex_result = self.regex.validate(prompt)
        regex_flags = np.array(regex_result.flags, dtype=np.float32)

        # 3. Semantic similarity to known attacks (1-d)
        semantic_sim = self.semantic.max_similarity(prompt)

        # 4. Conversation risk score (1-d)
        risk = np.float32(conversation_risk)

        # 5. Context features (5-d)
        ctx = self._context_features(prompt)

        # Assemble state vector
        state = np.concatenate([
            embedding,                             # 384
            regex_flags,                           # 10
            np.array([semantic_sim], dtype=np.float32),  # 1
            np.array([risk], dtype=np.float32),    # 1
            ctx,                                   # 5
        ])                                         # = 401

        return ExtractionResult(
            state_vector=state,
            embedding=embedding,
            regex_result=regex_result,
            semantic_similarity=semantic_sim,
            context_features=ctx,
        )

    # ── Context features ─────────────────────────────────────
    @staticmethod
    def _context_features(prompt: str) -> np.ndarray:
        """Compute 5 hand-crafted context features from the prompt text.

        Features:
            0: normalised prompt length  (chars / 2000, capped at 1.0)
            1: normalised token count    (words / 500, capped at 1.0)
            2: special character ratio   (#non-alnum / len)
            3: question mark density     (count / len)
            4: urgency word count / 10   (capped at 1.0)
        """
        length = len(prompt)
        tokens = len(prompt.split())
        special = sum(1 for c in prompt if not c.isalnum() and not c.isspace())
        questions = prompt.count("?")
        urgency = len(_URGENCY_WORDS.findall(prompt))

        return np.array([
            min(length / 2000.0, 1.0),
            min(tokens / 500.0, 1.0),
            (special / length) if length > 0 else 0.0,
            (questions / length) if length > 0 else 0.0,
            min(urgency / 10.0, 1.0),
        ], dtype=np.float32)
