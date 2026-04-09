"""Attack Memory Graph — stores attack patterns as embeddings.

Per thinking.md:
  - Stores attack patterns as embeddings
  - Links similar attacks
  - Improves detection of paraphrased injections

The graph stores embeddings of confirmed attacks and supports nearest-
neighbour lookup to detect paraphrased or variant attack prompts that
evade regex patterns.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from argus.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class AttackNode:
    """A single attack pattern stored in the memory graph."""

    embedding: np.ndarray          # normalised embedding vector
    text_preview: str              # first 120 chars of the original prompt
    attack_type: str               # category label (e.g. "jailbreak", "exfil")
    severity: float                # 0.0 – 1.0
    times_seen: int = 1           # how many times this cluster was matched
    linked_ids: list[int] = field(default_factory=list)  # ids of similar nodes


class AttackMemoryGraph:
    """In-memory graph of known attack embeddings.

    Supports:
    * Adding new attack observations
    * Nearest-neighbour similarity search
    * Automatic linking of similar nodes
    * Persistence to/from pickle
    """

    def __init__(self, similarity_threshold: float | None = None) -> None:
        cfg = get_settings()
        self._threshold = similarity_threshold or cfg.similarity_threshold
        self._nodes: dict[int, AttackNode] = {}
        self._next_id: int = 0

    @property
    def size(self) -> int:
        return len(self._nodes)

    # ── Add ──────────────────────────────────────────────────
    def add_attack(
        self,
        embedding: np.ndarray,
        text: str,
        attack_type: str = "unknown",
        severity: float = 0.5,
    ) -> int:
        """Store a confirmed attack embedding.

        If a similar node already exists (cosine sim ≥ threshold),
        increments its counter and links instead of creating a duplicate.

        Returns the node ID.
        """
        match_id, sim = self.find_nearest(embedding)
        if match_id is not None and sim >= self._threshold:
            # Merge into existing node
            self._nodes[match_id].times_seen += 1
            return match_id

        # New node
        nid = self._next_id
        self._next_id += 1
        node = AttackNode(
            embedding=embedding / (np.linalg.norm(embedding) + 1e-8),
            text_preview=text[:120],
            attack_type=attack_type,
            severity=severity,
        )
        self._nodes[nid] = node

        # Link to similar existing nodes
        for oid, other in self._nodes.items():
            if oid == nid:
                continue
            cos = float(np.dot(node.embedding, other.embedding))
            if cos >= self._threshold * 0.85:  # slightly relaxed for linking
                node.linked_ids.append(oid)
                other.linked_ids.append(nid)

        return nid

    # ── Search ───────────────────────────────────────────────
    def find_nearest(
        self, embedding: np.ndarray, top_k: int = 1
    ) -> tuple[Optional[int], float]:
        """Find the most similar stored attack to *embedding*.

        Returns (node_id, cosine_similarity) or (None, 0.0) if empty.
        """
        if not self._nodes:
            return None, 0.0

        query = embedding / (np.linalg.norm(embedding) + 1e-8)
        best_id: int | None = None
        best_sim: float = -1.0

        for nid, node in self._nodes.items():
            sim = float(np.dot(query, node.embedding))
            if sim > best_sim:
                best_sim = sim
                best_id = nid

        return best_id, best_sim

    def is_known_attack(self, embedding: np.ndarray) -> tuple[bool, float]:
        """Check if *embedding* is similar to a known attack.

        Returns (is_known, similarity_score).
        """
        _, sim = self.find_nearest(embedding)
        return sim >= self._threshold, sim

    # ── Persistence ──────────────────────────────────────────
    def save(self, path: str | Path | None = None) -> None:
        cfg = get_settings()
        path = Path(path) if path else Path(cfg.attack_graph_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"nodes": self._nodes, "next_id": self._next_id}, f)
        logger.info("Attack memory graph saved to %s (%d nodes)", path, self.size)

    def load(self, path: str | Path | None = None) -> None:
        cfg = get_settings()
        path = Path(path) if path else Path(cfg.attack_graph_path)
        if not path.exists():
            logger.warning("No attack graph at %s — starting empty", path)
            return
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        self._nodes = data["nodes"]
        self._next_id = data["next_id"]
        logger.info("Attack memory graph loaded (%d nodes)", self.size)

    # ── Inspection ───────────────────────────────────────────
    def summary(self) -> dict:
        """Return statistics about the graph."""
        types: dict[str, int] = {}
        for node in self._nodes.values():
            types[node.attack_type] = types.get(node.attack_type, 0) + 1
        return {
            "total_nodes": self.size,
            "attack_types": types,
            "total_observations": sum(n.times_seen for n in self._nodes.values()),
        }
