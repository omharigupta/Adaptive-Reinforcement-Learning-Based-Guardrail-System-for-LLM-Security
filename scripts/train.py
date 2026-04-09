"""CLI script to train the ARGUS DQN agent with synthetic data.

Usage:
    python scripts/train.py [--episodes N] [--prompts-per-episode N]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.defense.orchestrator import DefenseOrchestrator
from argus.training.trainer import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ARGUS DQN agent")
    parser.add_argument(
        "--episodes", type=int, default=1000, help="Number of training episodes"
    )
    parser.add_argument(
        "--prompts-per-episode", type=int, default=50, help="Prompts per episode"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    logger.info("Initialising ARGUS orchestrator...")
    orch = DefenseOrchestrator()

    logger.info(
        "Starting training: %d episodes × %d prompts",
        args.episodes, args.prompts_per_episode,
    )
    result = run_training(
        orchestrator=orch,
        n_episodes=args.episodes,
        prompts_per_episode=args.prompts_per_episode,
    )

    print(f"\n✓ Training complete")
    print(f"  Episodes   : {result['episodes_completed']}")
    print(f"  Avg reward : {result['avg_reward']:+.2f}")
    print(f"  Final ε    : {result['final_epsilon']:.4f}")


if __name__ == "__main__":
    main()
