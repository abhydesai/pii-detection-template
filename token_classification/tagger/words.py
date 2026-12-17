"""Puts the tokens of a text together into its words."""

import re
import unicodedata
from collections.abc import Sequence

# Scripts written without spaces between words: Thai, Lao, Burmese and Khmer, then
# Japanese and Chinese. A run of their letters is no word.
_WITHOUT_SPACES = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff"
    "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    "\U00020000-\U0003ffff]"
)


# The soft hyphen, the two joiners and the word joiner are inside a word. Other characters
# that are not shown, such as the zero-width space, end one.
_JOINERS = "\u00ad\u200c\u200d\u2060"

# The voicing marks of half-width katakana, which Unicode has as letters.
_HALF_WIDTH_MARKS = "\uff9e\uff9f"


def is_mark(character: str) -> bool:
    """Return whether the character belongs to the one before, as an accent does."""
    if character in _HALF_WIDTH_MARKS:
        return True
    return unicodedata.category(character).startswith("M")


def group_by_word(text: str, offsets: Sequence[tuple[int, int]]) -> list[range]:
    """Return the tokens of each word, in the text's order.

    A word is a run of letters and digits, and any other character is a word of its own.
    A token goes with the one before when it starts in the word that one ends in. In a
    script without spaces every token is alone, and so is a token of whitespace. This
    covers the usual ways a text is written. It does not try to find the words of every
    language.
    """
    words = _number_words(text)
    groups: list[range] = []
    previous = None  # the word the token before ends in
    for token, (start, end) in enumerate(offsets):
        shown = [words[at] for at in range(start, end) if not text[at].isspace()]
        if shown and shown[0] is not None and shown[0] == previous:
            groups[-1] = range(groups[-1].start, token + 1)
        else:
            groups.append(range(token, token + 1))
        previous = shown[-1] if shown else None
    return groups


def _number_words(text: str) -> list[int | None]:
    """Return the number of each character's word, `None` in a script without spaces."""
    numbers: list[int | None] = []
    number = 0
    in_word = False  # whether a letter that comes next is in the same word
    for character in text:
        if numbers and (is_mark(character) or character in _JOINERS):
            numbers.append(numbers[-1])
            continue
        without_spaces = _WITHOUT_SPACES.match(character) is not None
        letter = character.isalnum() and not without_spaces
        if not (letter and in_word):
            number += 1
        in_word = letter
        numbers.append(None if without_spaces else number)
    return numbers
