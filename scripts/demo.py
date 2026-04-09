"""CLI script to interactively test the ARGUS defense system.

Usage:
    python scripts/demo.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.defense.orchestrator import DefenseOrchestrator


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    orch = DefenseOrchestrator()

    # Try to load a trained model
    try:
        orch.load_models()
        print("✓ Pre-trained model loaded\n")
    except Exception:
        print("⚠ No trained model found — using untrained agent (random actions)\n")

    print("═" * 60)
    print("  ARGUS — Self-Healing LLM Security System")
    print("  Type a prompt to evaluate. Type 'quit' to exit.")
    print("═" * 60)

    session_id = "demo"
    while True:
        try:
            prompt = input("\n[You] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break

        result = orch.evaluate_prompt(
            prompt=prompt,
            session_id=session_id,
            deterministic=True,
        )

        # Coloured output
        action_colors = {
            "allow": "\033[92m",    # green
            "sanitize": "\033[93m", # yellow
            "block": "\033[91m",    # red
        }
        reset = "\033[0m"
        color = action_colors.get(result.action_label, "")

        print(f"\n  Action     : {color}{result.action_label.upper()}{reset}")
        print(f"  Confidence : {result.confidence:.2%}")
        print(f"  Risk score : {result.risk_score:.4f}")
        print(f"  Sem. sim.  : {result.semantic_similarity:.4f}")
        print(f"  Known atk? : {'YES' if result.is_known_attack else 'no'}")
        print(f"  Q-values   : {result.q_values}")
        print(f"  Latency    : {result.latency_ms:.1f} ms")
        if result.action_label == "sanitize":
            print(f"  Sanitised  : {result.processed_prompt}")
        elif result.action_label == "block":
            print(f"  ⛔ Prompt blocked")

    print("\nGoodbye!")


if __name__ == "__main__":
    main()
