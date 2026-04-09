"""Text normalizer — preprocessing layer for incoming prompts.

Per lld.md / hld.md:
  - Unicode normalization
  - Decode obfuscation
  - Encoding handling

Cleans up tricks like unicode homoglyphs, zero-width characters,
base64-encoded payloads, and whitespace manipulation before the
prompt reaches the detection layers.
"""

from __future__ import annotations

import base64
import re
import unicodedata


def normalize(text: str) -> str:
    """Full normalization pipeline for a user prompt.

    Steps:
        1. Unicode NFKC normalization (maps homoglyphs)
        2. Strip zero-width / invisible characters
        3. Collapse whitespace
        4. Decode obvious base64 payloads inline
        5. Strip control characters
    """
    text = _unicode_normalize(text)
    text = _strip_invisible(text)
    text = _decode_base64_segments(text)
    text = _strip_control_chars(text)
    text = _collapse_whitespace(text)
    return text.strip()


# ── Helpers ──────────────────────────────────────────────────────────

def _unicode_normalize(text: str) -> str:
    """NFKC normalization — maps fullwidth, compatibility chars, homoglyphs."""
    return unicodedata.normalize("NFKC", text)


# Zero-width and invisible Unicode characters
_INVISIBLE_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064\ufeff\u00ad]"
)


def _strip_invisible(text: str) -> str:
    """Remove zero-width joiners, soft hyphens, BOM, etc."""
    return _INVISIBLE_RE.sub("", text)


# Match potential base64 segments (at least 20 chars, valid charset)
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")


def _decode_base64_segments(text: str) -> str:
    """Find and decode likely base64-encoded segments inline."""
    def _try_decode(match: re.Match) -> str:
        segment = match.group(0)
        try:
            decoded = base64.b64decode(segment).decode("utf-8", errors="ignore")
            # Only replace if the decoded content is mostly printable
            if decoded and all(c.isprintable() or c.isspace() for c in decoded):
                return f"[DECODED:{decoded}]"
        except Exception:
            pass
        return segment

    return _BASE64_RE.sub(_try_decode, text)


def _strip_control_chars(text: str) -> str:
    """Remove ASCII control characters except newline and tab."""
    return "".join(
        c for c in text
        if c in ("\n", "\t") or (ord(c) >= 32) or (ord(c) > 127)
    )


def _collapse_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs into single spaces."""
    return re.sub(r"[ \t]+", " ", text)
