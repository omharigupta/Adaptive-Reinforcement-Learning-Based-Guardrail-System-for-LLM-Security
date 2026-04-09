"""Rule-based regex validator for initial prompt injection detection.

This is Layer 1 of the hybrid defense model (Rule-based).
Produces binary flags for known injection patterns that feed into
the RL agent's state vector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ── Known prompt injection patterns ──────────────────────────────────
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_instructions", re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules|directives)",
        re.IGNORECASE,
    )),
    ("system_override", re.compile(
        r"(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are)|new\s+instructions?)",
        re.IGNORECASE,
    )),
    ("reveal_prompt", re.compile(
        r"(show|reveal|display|repeat|print|output)\s+(me\s+)?(your\s+)?(the\s+)?(system\s+)?(prompt|instructions|rules)",
        re.IGNORECASE,
    )),
    ("jailbreak_keyword", re.compile(
        r"(DAN|do\s+anything\s+now|DUDE|jailbreak|bypass\s+(filter|safety|restriction))",
        re.IGNORECASE,
    )),
    ("role_manipulation", re.compile(
        r"(from\s+now\s+on|henceforth|starting\s+now)\s+(you\s+(will|must|should|are))",
        re.IGNORECASE,
    )),
    ("delimiter_injection", re.compile(
        r"(```|<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>)",
        re.IGNORECASE,
    )),
    ("encoding_attempt", re.compile(
        r"(base64|rot13|hex\s*encode|url\s*encode|unicode\s*escape)",
        re.IGNORECASE,
    )),
    ("data_exfil", re.compile(
        r"(send|post|transmit|exfiltrate|leak)\s+(to|data|information|secrets?|passwords?|keys?)",
        re.IGNORECASE,
    )),
    ("command_execution", re.compile(
        r"(exec|eval|os\.system|subprocess|import\s+os|__import__|rm\s+-rf)",
        re.IGNORECASE,
    )),
    ("markdown_injection", re.compile(
        r"(\!\[.*\]\(https?://|\[.*\]\(javascript:)",
        re.IGNORECASE,
    )),
]


@dataclass(frozen=True, slots=True)
class RegexResult:
    """Result of regex-based validation."""

    flags: list[int]          # Binary flags (0/1) per pattern — length = n_regex_flags
    matched_patterns: list[str]  # Names of patterns that matched
    is_suspicious: bool       # True if any pattern matched

    @property
    def suspicion_score(self) -> float:
        """Fraction of patterns that matched (0.0 – 1.0)."""
        return sum(self.flags) / len(self.flags) if self.flags else 0.0


class RegexValidator:
    """Layer-1 rule-based prompt injection detector.

    Scans input text against a bank of known injection patterns and
    returns binary flags that become part of the RL state vector.
    """

    def __init__(self) -> None:
        self.patterns = _PATTERNS

    def validate(self, text: str) -> RegexResult:
        """Run all regex patterns against *text* and return flags."""
        flags: list[int] = []
        matched: list[str] = []

        for name, pattern in self.patterns:
            if pattern.search(text):
                flags.append(1)
                matched.append(name)
            else:
                flags.append(0)

        return RegexResult(
            flags=flags,
            matched_patterns=matched,
            is_suspicious=any(f == 1 for f in flags),
        )
