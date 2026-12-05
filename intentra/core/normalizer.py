"""Text normalization and tokenization utilities for Intentra Core."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Tuple, FrozenSet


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


# Words that start a new clause. Negation scope and free-text slots stop here.
BOUNDARY_WORDS = frozenset({
    # English
    "and", "but", "then", "also", "however", "instead", "while",
    # Turkish
    "ve", "ama", "fakat", "ancak", "sonra", "ayrıca",
})

# Abbreviations whose trailing period does not end a clause ("Dr. Smith").
ABBREVIATIONS = frozenset({
    "dr", "mr", "mrs", "ms", "prof", "st", "jr", "sr",
    "sn", "av", "doç", "uzm", "yrd",
})

# A gap between two words (punctuation and whitespace only) that ends a clause:
# a comma, semicolon, colon, sentence end or line break, or a spaced dash.
_CLAUSE_GAP = re.compile(r"[.,;:!?…](?=\s)|\n|\s[-–—]+\s")


@dataclass(frozen=True)
class Token:
    """One word of the input, with its normalized form and original position."""

    norm: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedText:
    """Normalized input plus word tokens aligned to the original text."""

    original: str
    normalized: str
    words: Tuple[str, ...]
    tokens: Tuple[Token, ...]
    boundaries: FrozenSet[int]
    aligned: bool

    def span_text(self, start: int, end: int) -> str:
        """Return the original text covering words ``start`` up to ``end``.

        Falls back to the normalized words when the original text cannot be
        aligned word by word.
        """
        if start >= end:
            return ""
        if self.aligned:
            return self.original[self.tokens[start].start:self.tokens[end - 1].end]
        return " ".join(self.words[start:end])


def _is_separator(char: str) -> bool:
    folded = unicodedata.normalize("NFKC", char).casefold()
    return not folded or all(
        item.isspace() or unicodedata.category(item)[0] in {"P", "S"}
        for item in folded
    )


def parse_text(text: str) -> ParsedText:
    """Normalize ``text`` and split it into words that keep original offsets."""
    normalized = normalize(text)
    words = tuple(normalized.split())

    raw_tokens = []
    begin = None
    for index, char in enumerate(text):
        if _is_separator(char):
            if begin is not None:
                raw_tokens.append((begin, index))
                begin = None
        elif begin is None:
            begin = index
    if begin is not None:
        raw_tokens.append((begin, len(text)))

    tokens = tuple(
        Token(norm=normalize(text[start:end]), text=text[start:end], start=start, end=end)
        for start, end in raw_tokens
    )

    aligned = (
        all(token.norm and len(token.norm.split()) == 1 for token in tokens)
        and tuple(token.norm for token in tokens) == words
    )

    if not aligned:
        return ParsedText(
            original=text,
            normalized=normalized,
            words=words,
            tokens=tuple(Token(norm=word, text=word, start=-1, end=-1) for word in words),
            boundaries=frozenset(),
            aligned=False,
        )

    boundaries = set()
    for index in range(1, len(tokens)):
        gap = text[tokens[index - 1].end:tokens[index].start]
        abbreviation = tokens[index - 1].norm in ABBREVIATIONS
        for gap_match in _CLAUSE_GAP.finditer(gap):
            if abbreviation and gap_match.group() == ".":
                continue
            boundaries.add(index)
            break

    return ParsedText(
        original=text,
        normalized=normalized,
        words=words,
        tokens=tokens,
        boundaries=frozenset(boundaries),
        aligned=True,
    )
