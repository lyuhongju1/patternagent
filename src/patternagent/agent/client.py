"""Anthropic client for this project. The key is read from PATTERNAGENT_ANTHROPIC_API_KEY if
set, else from ANTHROPIC_API_KEY, and passed to the client directly. The key is never printed."""
from __future__ import annotations

import os

KEY_VARS = ("PATTERNAGENT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")


def make_client(max_retries: int = 6):
    import anthropic
    for name in KEY_VARS:
        key = os.environ.get(name)
        if key:
            return anthropic.Anthropic(api_key=key, max_retries=max_retries)
    raise RuntimeError(f"no API key found in {KEY_VARS}")
