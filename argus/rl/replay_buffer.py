"""Experience replay buffer for the DQN agent.

Stores (state, action, reward, next_state, done) transitions and
supports uniform random sampling for mini-batch training.
"""

from __future__ import annotations

import random
from collections import deque
from typing import NamedTuple

import numpy as np
import torch


class Transition(NamedTuple):
    """A single experience tuple."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size circular replay buffer with uniform sampling.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions to store.
    """

    def __init__(self, capacity: int = 50_000) -> None:
        self._buffer: deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition."""
        self._buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample a random mini-batch and return as tensors.

        Returns
        -------
        dict with keys: states, actions, rewards, next_states, dones
        """
        batch = random.sample(self._buffer, min(batch_size, len(self)))
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.tensor(
            np.array([t.next_state for t in batch]), dtype=torch.float32
        )
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "dones": dones,
        }

    def __len__(self) -> int:
        return len(self._buffer)
