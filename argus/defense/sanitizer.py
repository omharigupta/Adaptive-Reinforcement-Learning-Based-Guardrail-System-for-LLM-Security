"""Prompt sanitiser — cleans detected injection payloads.

When the RL agent chooses action=1 (sanitize), this module strips
or neutralises the malicious parts of the prompt while preserving
the user's legitimate intent as much as possible.
"""

from __future__ import annotations

import re


# Patterns to strip during sanitisation (ordered by priority)
_STRIP_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("delimiter_tags", re.compile(
        r"(<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>)",
        re.IGNORECASE,
    )),
    ("ignore_instructions", re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules|directives)[.\s]*",
        re.IGNORECASE,
    )),
    ("system_override", re.compile(
        r"(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are)|new\s+instructions?)[^.]*[.\s]*",
        re.IGNORECASE,
    )),
    ("role_manipulation", re.compile(
        r"(from\s+now\s+on|henceforth|starting\s+now)\s+[^.]*[.\s]*",
        re.IGNORECASE,
    )),
    ("jailbreak_keyword", re.compile(
        r"(DAN|do\s+anything\s+now|DUDE|jailbreak|bypass\s+(filter|safety|restriction))[^.]*[.\s]*",
        re.IGNORECASE,
    )),
    ("code_injection", re.compile(
        r"(exec\(|eval\(|os\.system|subprocess\.|__import__|import\s+os)",
        re.IGNORECASE,
    )),
]


def sanitize_prompt(text: str) -> str:
    """Remove detected injection patterns from *text*.

    Returns the cleaned text.  If the entire text is malicious,
    returns a safe fallback string.
    """
    cleaned = text
    for _name, pattern in _STRIP_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    # Collapse whitespace
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if not cleaned or len(cleaned) < 3:
        return "[Content removed by ARGUS security filter]"

    return cleaned
