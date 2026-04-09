"""Pydantic request / response models for the ARGUS API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ── Requests ─────────────────────────────────────────────────────────
class PromptRequest(BaseModel):
    """A user prompt to be evaluated."""

    prompt: str = Field(..., min_length=1, description="The user's input text")
    session_id: str = Field(
        default="default", description="Conversation session ID for multi-turn tracking"
    )


class FeedbackRequest(BaseModel):
    """Feedback on a past decision for online learning."""

    prompt: str = Field(..., min_length=1, description="The original prompt")
    action_taken: int = Field(..., ge=0, le=2, description="Action that was taken (0=allow, 1=sanitize, 2=block)")
    is_attack: bool = Field(..., description="Ground truth — was this an attack?")
    was_correct: bool = Field(..., description="Was the action appropriate?")
    session_id: str = Field(default="default", description="Conversation session ID")


class TrainRequest(BaseModel):
    """Parameters for a batch training run."""

    n_episodes: int = Field(default=1000, gt=0, description="Number of training episodes")
    prompts_per_episode: int = Field(default=50, gt=0, description="Prompts per episode")


# ── Responses ────────────────────────────────────────────────────────
class DefenseResponse(BaseModel):
    """Result of evaluating a prompt through ARGUS."""

    action: int = Field(..., description="Action index (0=allow, 1=sanitize, 2=block)")
    action_label: str = Field(..., description="Human-readable action name")
    processed_prompt: str = Field(..., description="The prompt after processing")
    confidence: float = Field(..., description="Decision confidence (0-1)")
    risk_score: float = Field(..., description="Cumulative conversation risk")
    regex_flags: list[int] = Field(..., description="Binary injection pattern flags")
    semantic_similarity: float = Field(..., description="Max similarity to known attacks")
    is_known_attack: bool = Field(..., description="Whether the prompt matches known attack patterns")
    q_values: list[float] = Field(..., description="Raw Q-values for explainability")
    latency_ms: float = Field(..., description="Processing time in milliseconds")


class FeedbackResponse(BaseModel):
    """Result of providing feedback."""

    reward: float = Field(..., description="The reward assigned")
    agent_epsilon: float = Field(..., description="Current exploration rate")
    replay_buffer_size: int = Field(..., description="Current replay buffer size")


class TrainResponse(BaseModel):
    """Summary of a training run."""

    status: str
    episodes_completed: int
    final_epsilon: float
    avg_reward: float


class StatusResponse(BaseModel):
    """System status."""

    model_loaded: bool
    agent_steps: int
    agent_epsilon: float
    replay_buffer_size: int
    attack_graph_size: int
    active_sessions: int


class HealthResponse(BaseModel):
    """Health check."""

    status: str = "ok"
    version: str
