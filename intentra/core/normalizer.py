"""Text normalization utilities for Intentra Core."""

import re
import unicodedata


def normalize(text: str) -> str:
    """Normalize text for deterministic phrase matching."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = unicodedata.normalize("NFKC", text).casefold()
    # Replace punctuation/symbols with spaces, preserving letters and numbers.
    text = "".join(
        " " if unicodedata.category(char)[0] in {"P", "S"} else char
        for char in text
    )
    return re.sub(r"\s+", " ", text).strip()
