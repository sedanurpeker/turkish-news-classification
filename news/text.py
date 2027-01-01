"""Turkish text preparation. The same code is used for training and in the app."""

import re
from collections.abc import Iterator

WORD = re.compile(r"[^\W\d_]{2,}")
# Turkish adds endings to words: ekonomi, ekonomide, ekonominin. The first six letters keep them together.
STEM_LENGTH = 6


def lower(text: str) -> str:
    """Python makes i from I, but in Turkish the small letter of I is ı and the small letter of İ is i."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def stem(word: str) -> str:
    return lower(word)[:STEM_LENGTH]


def stems(text: str) -> list[str]:
    return [stem(word) for word in WORD.findall(text)]


def words(text: str) -> Iterator[tuple[int, int, str]]:
    """Start, end and stem of each word, so that the app can mark the words in the original text."""
    for found in WORD.finditer(text):
        yield found.start(), found.end(), stem(found.group())
