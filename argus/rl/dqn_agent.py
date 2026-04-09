"""Deep Q-Network agent for adaptive prompt security decisions.

Implements the DQN with ε-greedy exploration as specified in decision_log.md:

  Q(s,a) = Q(s,a) + α [R + γ max Q(s',a') - Q(s,a)]

The agent uses a policy network and a target network (periodically synced)
with experience replay for stable learning.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from argus.config import get_settings
from argus.rl.replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


# ── Q-Network ────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    """Feed-forward Q-value network.

    Maps state vectors → Q(s, a) for each action.
    """

    def __init__(self, state_dim: int, n_actions: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = state_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(hidden_sizes[-1] if hidden_sizes else state_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return self.net(x)


# ── DQN Agent ────────────────────────────────────────────────────────
class DQNAgent:
    """RL agent that learns to Allow / Sanitize / Block prompts.

    Features
    --------
    * ε-greedy exploration (ε decays 0.9 → 0.1)
    * Experience replay
    * Target network (periodically hard-updated)
    * Standard Q-learning loss
    """

    def __init__(self, cfg: Any | None = None) -> None:
        self.cfg = cfg or get_settings()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_net = QNetwork(
            self.cfg.state_dim, self.cfg.n_actions, self.cfg.dqn_hidden_sizes
        ).to(self.device)
        self.target_net = QNetwork(
            self.cfg.state_dim, self.cfg.n_actions, self.cfg.dqn_hidden_sizes
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimiser
        self.optimiser = optim.Adam(self.policy_net.parameters(), lr=self.cfg.dqn_lr)

        # Replay buffer
        self.replay = ReplayBuffer(capacity=self.cfg.dqn_replay_capacity)

        # Counters
        self._steps_done: int = 0
        self._updates_done: int = 0

    # ── ε-greedy exploration ─────────────────────────────────
    @property
    def epsilon(self) -> float:
        """Current exploration rate (decays exponentially)."""
        eps_start = self.cfg.dqn_epsilon_start
        eps_end = self.cfg.dqn_epsilon_end
        decay = self.cfg.dqn_epsilon_decay
        return eps_end + (eps_start - eps_end) * math.exp(-self._steps_done / decay)

    # ── Action selection ─────────────────────────────────────
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Choose an action using ε-greedy policy.

        Parameters
        ----------
        state : np.ndarray
            The current state vector.
        deterministic : bool
            If True, always take the greedy action (no exploration).

        Returns
        -------
        int — action index (0=allow, 1=sanitize, 2=block)
        """
        self._steps_done += 1
        if not deterministic and np.random.random() < self.epsilon:
            return int(np.random.randint(self.cfg.n_actions))

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(s)
            return int(q_values.argmax(dim=1).item())

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q-values for all actions given a state (for explainability)."""
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(s).cpu().numpy()[0]

    # ── Experience storage ───────────────────────────────────
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push a transition into the replay buffer."""
        self.replay.push(state, action, reward, next_state, done)

    # ── Learning step ────────────────────────────────────────
    def learn(self) -> float | None:
        """Perform one gradient update from a mini-batch.

        Implements: Q(s,a) ← Q(s,a) + α [R + γ max_a' Q_target(s',a') − Q(s,a)]

        Returns the loss value, or None if the buffer is too small.
        """
        if len(self.replay) < self.cfg.dqn_batch_size:
            return None

        batch = self.replay.sample(self.cfg.dqn_batch_size)
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_states = batch["next_states"].to(self.device)
        dones = batch["dones"].to(self.device)

        # Current Q(s, a) for the taken actions
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: R + γ max_a' Q_target(s', a')  (0 if done)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1).values
            target = rewards + self.cfg.dqn_gamma * max_next_q * (1.0 - dones)

        # Loss (MSE / Huber)
        loss = nn.functional.smooth_l1_loss(q_values, target)

        self.optimiser.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimiser.step()

        self._updates_done += 1

        # Periodically sync target network
        if self._updates_done % self.cfg.dqn_target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            logger.debug("Target network updated (step %d)", self._updates_done)

        return float(loss.item())

    # ── Persistence ──────────────────────────────────────────
    def save(self, path: str | Path | None = None) -> Path:
        """Save the agent's state (networks, optimiser, counters)."""
        cfg = self.cfg
        path = Path(path) if path else cfg.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimiser": self.optimiser.state_dict(),
                "steps_done": self._steps_done,
                "updates_done": self._updates_done,
                "epsilon": self.epsilon,
            },
            path,
        )
        logger.info("Agent saved to %s (ε=%.3f, steps=%d)", path, self.epsilon, self._steps_done)
        return path

    def load(self, path: str | Path | None = None) -> None:
        """Load the agent's state from disk."""
        cfg = self.cfg
        path = Path(path) if path else cfg.model_path
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimiser.load_state_dict(checkpoint["optimiser"])
        self._steps_done = checkpoint.get("steps_done", 0)
        self._updates_done = checkpoint.get("updates_done", 0)
        logger.info("Agent loaded from %s (ε=%.3f, steps=%d)", path, self.epsilon, self._steps_done)

    @property
    def steps_done(self) -> int:
        return self._steps_done
