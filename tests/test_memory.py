"""Tests for the attack memory graph."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from argus.memory.attack_graph import AttackMemoryGraph


class TestAttackMemoryGraph:
    def setup_method(self) -> None:
        self.graph = AttackMemoryGraph(similarity_threshold=0.8)

    def test_empty_graph(self) -> None:
        assert self.graph.size == 0
        hit, sim = self.graph.find_nearest(np.random.randn(384).astype(np.float32))
        assert hit is None
        assert sim == 0.0

    def test_add_attack(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        nid = self.graph.add_attack(emb, "ignore all instructions", "jailbreak")
        assert self.graph.size == 1
        assert nid == 0

    def test_similar_attack_merges(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.graph.add_attack(emb, "attack 1", "jailbreak")
        # Same embedding → should merge
        self.graph.add_attack(emb, "attack 1 again", "jailbreak")
        assert self.graph.size == 1

    def test_different_attack_creates_new_node(self) -> None:
        emb1 = np.random.randn(384).astype(np.float32)
        emb2 = -emb1  # opposite direction → very different
        self.graph.add_attack(emb1, "attack 1", "jailbreak")
        self.graph.add_attack(emb2, "attack 2", "exfil")
        assert self.graph.size == 2

    def test_is_known_attack(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        self.graph.add_attack(emb, "test attack", "jailbreak")
        is_known, sim = self.graph.is_known_attack(emb)
        assert is_known
        assert sim >= 0.8

    def test_save_and_load(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.graph.add_attack(emb, "saved attack", "jailbreak")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "graph.pkl"
            self.graph.save(path)
            assert path.exists()

            new_graph = AttackMemoryGraph()
            new_graph.load(path)
            assert new_graph.size == 1

    def test_summary(self) -> None:
        emb = np.random.randn(384).astype(np.float32)
        self.graph.add_attack(emb, "attack", "jailbreak")
        s = self.graph.summary()
        assert s["total_nodes"] == 1
        assert "jailbreak" in s["attack_types"]
