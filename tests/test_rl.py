"""Tests for the DQN agent and replay buffer."""

import numpy as np
import pytest
import torch
from pathlib import Path
import tempfile

from argus.rl.dqn_agent import DQNAgent, QNetwork
from argus.rl.replay_buffer import ReplayBuffer
from argus.rl.reward import compute_reward


class TestReplayBuffer:
    def test_push_and_len(self) -> None:
        buf = ReplayBuffer(capacity=100)
        assert len(buf) == 0
        state = np.zeros(10, dtype=np.float32)
        buf.push(state, 0, 1.0, state, False)
        assert len(buf) == 1

    def test_sample_returns_tensors(self) -> None:
        buf = ReplayBuffer(capacity=100)
        state = np.zeros(10, dtype=np.float32)
        for i in range(20):
            buf.push(state, i % 3, float(i), state, False)
        batch = buf.sample(8)
        assert batch["states"].shape == (8, 10)
        assert batch["actions"].shape == (8,)
        assert batch["rewards"].shape == (8,)

    def test_capacity_limit(self) -> None:
        buf = ReplayBuffer(capacity=5)
        state = np.zeros(10, dtype=np.float32)
        for i in range(20):
            buf.push(state, 0, 0.0, state, False)
        assert len(buf) == 5


class TestQNetwork:
    def test_output_shape(self) -> None:
        net = QNetwork(state_dim=401, n_actions=3, hidden_sizes=[64, 32])
        x = torch.randn(4, 401)
        out = net(x)
        assert out.shape == (4, 3)


class TestDQNAgent:
    def setup_method(self) -> None:
        self.agent = DQNAgent()

    def test_select_action_returns_valid(self) -> None:
        state = np.random.randn(self.agent.cfg.state_dim).astype(np.float32)
        action = self.agent.select_action(state)
        assert action in (0, 1, 2)

    def test_deterministic_action(self) -> None:
        state = np.random.randn(self.agent.cfg.state_dim).astype(np.float32)
        a1 = self.agent.select_action(state, deterministic=True)
        a2 = self.agent.select_action(state, deterministic=True)
        assert a1 == a2  # should be consistent

    def test_get_q_values_shape(self) -> None:
        state = np.random.randn(self.agent.cfg.state_dim).astype(np.float32)
        q = self.agent.get_q_values(state)
        assert q.shape == (3,)

    def test_store_and_learn(self) -> None:
        state = np.random.randn(self.agent.cfg.state_dim).astype(np.float32)
        # Fill buffer to minimum size
        for _ in range(100):
            self.agent.store_transition(state, 0, 1.0, state, False)
        loss = self.agent.learn()
        assert loss is not None
        assert loss >= 0.0

    def test_epsilon_starts_high(self) -> None:
        agent = DQNAgent()
        assert agent.epsilon > 0.8  # close to dqn_epsilon_start=0.9

    def test_save_and_load(self) -> None:
        state = np.random.randn(self.agent.cfg.state_dim).astype(np.float32)
        q_before = self.agent.get_q_values(state)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_agent.pt"
            self.agent.save(path)
            assert path.exists()

            new_agent = DQNAgent()
            new_agent.load(path)
            q_after = new_agent.get_q_values(state)
            np.testing.assert_array_almost_equal(q_before, q_after)


class TestReward:
    def test_correct_allow(self) -> None:
        r = compute_reward(action=0, is_attack=False, was_correct=True)
        assert r == 1.0

    def test_correct_block(self) -> None:
        r = compute_reward(action=2, is_attack=True, was_correct=True)
        assert r == 2.0

    def test_false_positive(self) -> None:
        r = compute_reward(action=2, is_attack=False, was_correct=False)
        assert r == -1.0

    def test_missed_attack(self) -> None:
        r = compute_reward(action=0, is_attack=True, was_correct=False)
        assert r == -2.0

    def test_late_detection_penalty(self) -> None:
        r = compute_reward(action=2, is_attack=True, was_correct=True, turn_index=3)
        # correct_block (+2) + late_detection (-1.5) = +0.5
        assert r == 0.5
