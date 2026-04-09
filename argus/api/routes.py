"""ARGUS API route definitions."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from argus.api.schemas import (
    DefenseResponse,
    FeedbackRequest,
    FeedbackResponse,
    PromptRequest,
    StatusResponse,
    TrainRequest,
    TrainResponse,
)
from argus.defense.orchestrator import DefenseOrchestrator

logger = logging.getLogger(__name__)

router = APIRouter()

# Shared orchestrator instance — injected in app.py lifespan
orchestrator: DefenseOrchestrator = DefenseOrchestrator()


# ── POST /evaluate ───────────────────────────────────────────────────
@router.post("/evaluate", response_model=DefenseResponse, tags=["security"])
async def evaluate_prompt(req: PromptRequest) -> DefenseResponse:
    """Evaluate a user prompt through the ARGUS defense pipeline.

    Returns the action taken (allow/sanitize/block) along with
    diagnostic information for explainability.
    """
    result = orchestrator.evaluate_prompt(
        prompt=req.prompt,
        session_id=req.session_id,
        deterministic=orchestrator.is_loaded,
    )
    return DefenseResponse(
        action=result.action,
        action_label=result.action_label,
        processed_prompt=result.processed_prompt,
        confidence=result.confidence,
        risk_score=result.risk_score,
        regex_flags=result.regex_flags,
        semantic_similarity=result.semantic_similarity,
        is_known_attack=result.is_known_attack,
        q_values=result.q_values,
        latency_ms=result.latency_ms,
    )


# ── POST /feedback ───────────────────────────────────────────────────
@router.post("/feedback", response_model=FeedbackResponse, tags=["learning"])
async def provide_feedback(req: FeedbackRequest) -> FeedbackResponse:
    """Provide feedback on a past decision to improve the RL agent."""
    reward = orchestrator.provide_feedback(
        prompt=req.prompt,
        action_taken=req.action_taken,
        is_attack=req.is_attack,
        was_correct=req.was_correct,
        session_id=req.session_id,
    )
    return FeedbackResponse(
        reward=reward,
        agent_epsilon=round(orchestrator.agent.epsilon, 4),
        replay_buffer_size=len(orchestrator.agent.replay),
    )


# ── POST /train ──────────────────────────────────────────────────────
@router.post("/train", response_model=TrainResponse, tags=["learning"])
async def train_agent(req: TrainRequest) -> TrainResponse:
    """Run a batch training loop using synthetic attack/benign data."""
    from argus.training.trainer import run_training

    result = run_training(
        orchestrator=orchestrator,
        n_episodes=req.n_episodes,
        prompts_per_episode=req.prompts_per_episode,
    )
    return TrainResponse(**result)


# ── GET /status ──────────────────────────────────────────────────────
@router.get("/status", response_model=StatusResponse, tags=["system"])
async def get_status() -> StatusResponse:
    """Return the current system status."""
    return StatusResponse(
        model_loaded=orchestrator.is_loaded,
        agent_steps=orchestrator.agent.steps_done,
        agent_epsilon=round(orchestrator.agent.epsilon, 4),
        replay_buffer_size=len(orchestrator.agent.replay),
        attack_graph_size=orchestrator.attack_graph.size,
        active_sessions=orchestrator.tracker.active_sessions,
    )
