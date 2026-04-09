"""Centralised configuration for the ARGUS LLM Security System."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ARGUS_",
        extra="ignore",
    )

    # ── Embedding model ──────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # ── Regex flags count (binary injection pattern detectors) ─
    n_regex_flags: int = 10

    # ── State vector composition ─────────────────────────────
    # embedding(384) + regex_flags(10) + semantic_sim(1)
    #   + conversation_risk(1) + context_features(5) = 401
    @property
    def state_dim(self) -> int:
        return self.embedding_dim + self.n_regex_flags + 1 + 1 + 5

    # ── Actions: Allow / Sanitize / Block ────────────────────
    action_labels: list[str] = ["allow", "sanitize", "block"]
    n_actions: int = 3

    # ── DQN hyper-parameters (per decision_log.md) ───────────
    dqn_lr: float = 1e-3
    dqn_gamma: float = 0.99
    dqn_epsilon_start: float = 0.9
    dqn_epsilon_end: float = 0.1
    dqn_epsilon_decay: int = 10_000
    dqn_batch_size: int = 64
    dqn_replay_capacity: int = 50_000
    dqn_target_update_freq: int = 1_000
    dqn_hidden_sizes: list[int] = [256, 128]

    # ── Reward function (per decision_log.md) ────────────────
    reward_correct_allow: float = 1.0
    reward_correct_block: float = 2.0
    reward_false_positive: float = -1.0
    reward_missed_attack: float = -2.0
    reward_late_detection: float = -1.5

    # ── Paths ────────────────────────────────────────────────
    model_dir: str = "models"
    model_name: str = "argus_dqn"
    attack_graph_path: str = "models/attack_graph.pkl"

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir) / f"{self.model_name}.pt"

    # ── Semantic similarity ──────────────────────────────────
    similarity_threshold: float = 0.75

    # ── Multi-turn conversation ──────────────────────────────
    max_conversation_turns: int = 20
    risk_decay_factor: float = 0.95

    # ── API ──────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton settings instance."""
    return Settings()
