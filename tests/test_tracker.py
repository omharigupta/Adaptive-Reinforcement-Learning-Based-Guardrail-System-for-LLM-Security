"""Tests for the conversation tracker."""

import numpy as np
import pytest

from argus.tracker.conversation import ConversationTracker


class TestConversationTracker:
    def setup_method(self) -> None:
        self.tracker = ConversationTracker()

    def test_initial_risk_is_zero(self) -> None:
        assert self.tracker.get_risk("session1") == 0.0

    def test_risk_increases_with_suspicious_turns(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        r1 = self.tracker.record_turn("s1", "turn 1", emb, action=0, risk_contribution=2.0)
        assert r1 > 0.0
        r2 = self.tracker.record_turn("s1", "turn 2", emb, action=0, risk_contribution=3.0)
        assert r2 > r1

    def test_risk_decays_with_benign_turns(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.tracker.record_turn("s1", "attack", emb, action=2, risk_contribution=5.0)
        high_risk = self.tracker.get_risk("s1")
        # Several benign turns with zero contribution
        for i in range(10):
            self.tracker.record_turn("s1", "benign", emb, action=0, risk_contribution=0.0)
        decayed = self.tracker.get_risk("s1")
        assert decayed < high_risk

    def test_context_features_shape(self) -> None:
        features = self.tracker.get_context_features("empty_session")
        assert features.shape == (5,)

    def test_context_features_after_turns(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.tracker.record_turn("s1", "turn", emb, action=0, risk_contribution=1.0)
        features = self.tracker.get_context_features("s1")
        assert features.shape == (5,)
        assert features[0] > 0  # turn count normalised

    def test_clear_session(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.tracker.record_turn("s1", "turn", emb, action=0, risk_contribution=1.0)
        assert self.tracker.active_sessions >= 1
        self.tracker.clear_session("s1")
        assert self.tracker.get_risk("s1") == 0.0

    def test_multiple_sessions(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.tracker.record_turn("s1", "turn", emb, action=0, risk_contribution=1.0)
        self.tracker.record_turn("s2", "turn", emb, action=2, risk_contribution=3.0)
        assert self.tracker.get_risk("s1") != self.tracker.get_risk("s2")
