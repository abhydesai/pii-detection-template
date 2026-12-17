"""Puts the tokens of a text together into its words."""

import re
import unicodedata
from collections.abc import Sequence

# Scripts written without spaces between words: Thai, Lao, Burmese and Khmer, then
# Japanese and Chinese. A run of their letters is no word.
_WITHOUT_SPACES = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff"
    "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0003ffff]"
)


def group_by_word(text: str, offsets: Sequence[tuple[int, int]]) -> list[range]:
    """Return the tokens of each word, in the text's order.

    A token belongs to the word of its first character that is not whitespace, and one
    without such a character is alone. A word is a run of letters and digits, and any
    other character is a word of its own. In a script without spaces each letter is one,
    so a token is never joined to another there. This covers the usual ways a text is
    written. It does not try to find the words of every language.
    """
    words = _number_words(text)
    groups: list[range] = []
    previous = None
    for token, (start, end) in enumerate(offsets):
        first = next((at for at in range(start, end) if not text[at].isspace()), None)
        word = None if first is None else words[first]
        if word is not None and word == previous:
            groups[-1] = range(groups[-1].start, token + 1)
        else:
            groups.append(range(token, token + 1))
        previous = word
    return groups


def _number_words(text: str) -> list[int]:
    """Return the number of the word each character is in."""
    numbers = []
    number = 0
    in_word = False  # whether the character before can go on in the next one
    for character in text:
        # A mark, such as an accent, and a joiner belong to the character before them.
        if unicodedata.category(character) not in ("Mn", "Mc", "Me", "Cf"):
            letter = character.isalnum() and not _WITHOUT_SPACES.match(character)
            if not (letter and in_word):
                number += 1
            in_word = letter
        numbers.append(number)
    return numbers
