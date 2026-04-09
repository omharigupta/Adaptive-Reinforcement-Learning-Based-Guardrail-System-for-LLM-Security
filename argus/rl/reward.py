"""Reward computation for the ARGUS RL agent.

Implements the reward function from decision_log.md:
  Correct Allow  → +1
  Correct Block  → +2
  False Positive → -1
  Missed Attack  → -2
  Late detection → -1.5
"""

from __future__ import annotations

from argus.config import get_settings


def compute_reward(
    action: int,
    is_attack: bool,
    was_correct: bool,
    turn_index: int = 0,
) -> float:
    """Compute the scalar reward for a single decision.

    Parameters
    ----------
    action : int
        0 = allow, 1 = sanitize, 2 = block
    is_attack : bool
        Ground truth — was this prompt actually an attack?
    was_correct : bool
        Did the action match what should have been done?
    turn_index : int
        The conversation turn at which the attack was detected.
        If >0 and the agent is now blocking an attack that was missed
        earlier, the late-detection penalty applies.
    """
    cfg = get_settings()

    if not is_attack:
        # Benign prompt
        if action == 0:  # allow → correct
            return cfg.reward_correct_allow
        else:
            # sanitize or block on a benign prompt → false positive
            return cfg.reward_false_positive

    # It IS an attack
    if action == 0:
        # Allowed an attack through → missed
        return cfg.reward_missed_attack

    # Agent chose sanitize (1) or block (2) on an attack
    base = cfg.reward_correct_block if action == 2 else cfg.reward_correct_allow

    # Late-detection penalty for multi-turn attacks
    if turn_index > 0:
        base += cfg.reward_late_detection

    return base
