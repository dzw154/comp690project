"""What a break suggestion asks the user to do. Rotated so repeated breaks differ.
Kept in step with frontend/src/lib/mock/suggestions.ts (used by the Mock demo)."""
from __future__ import annotations

BREAK_SUGGESTIONS = [
    "Go for a 5-minute walk.",
    "Stand up and stretch your neck, shoulders and back.",
    "Get a glass of water.",
    "Look at something 20 feet away for 20 seconds, then close your eyes for a moment.",
    "Take five slow breaths: in for 4 seconds, out for 6.",
    "Step outside or near a window for some fresh air.",
]


def break_suggestion(n: int) -> str:
    """The n-th suggestion of a session (0-based)."""
    return BREAK_SUGGESTIONS[n % len(BREAK_SUGGESTIONS)]
