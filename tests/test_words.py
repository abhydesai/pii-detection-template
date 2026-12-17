"""The tokens of a word are put together, for every kind of tokenizer."""

import pytest

from tests.tiny_tokenizers import KINDS, tiny_tokenizer
from token_classification.tagger.words import group_by_word


@pytest.mark.parametrize("kind", KINDS)
def test_each_word_and_each_sign_is_a_group_of_its_own(kind: str) -> None:
    text = "Ann Nilsen-Lee, in Bergen (2019)."
    offsets = tiny_tokenizer(kind).encode(text, add_special_tokens=False).offsets
    groups = group_by_word(text, offsets)
    assert [token for group in groups for token in group] == list(range(len(offsets)))
    found = [text[offsets[g.start][0] : offsets[g.stop - 1][1]].strip() for g in groups]
    words = ["Ann", "Nilsen", "-", "Lee", ",", "in", "Bergen", "(", "2019", ")", "."]
    assert [word for word in found if word] == words


@pytest.mark.parametrize(
    ("text", "offsets", "groups"),
    [
        ("Zoe\u0308s", [(0, 3), (3, 4), (4, 5)], [range(3)]),  # an accent of its own
        ("\u0646\u200c\u0645", [(0, 1), (2, 3)], [range(2)]),  # a joiner in a word
        ("\U0001f469a", [(0, 1), (0, 1), (1, 2)], [range(2), range(2, 3)]),
        ("\u6771\u4eac", [(0, 1), (1, 2)], [range(1), range(1, 2)]),  # no spaces
        ("\uff76\uff85", [(0, 1), (1, 2)], [range(1), range(1, 2)]),  # in half width
        ("(\uff9f)", [(0, 1), (1, 2), (2, 3)], [range(n, n + 1) for n in range(3)]),
        ("a  b", [(0, 1), (1, 2), (2, 2), (2, 4)], [range(n, n + 1) for n in range(4)]),
        ("\u6771\u4eac", [(0, 1), (0, 1), (1, 2)], [range(n, n + 1) for n in range(3)]),
        ("Ann\u200bLee", [(0, 3), (3, 4), (4, 7)], [range(n, n + 1) for n in range(3)]),
        ("Ann-Lee", [(0, 5), (5, 7)], [range(2)]),  # a token across two words
        ("", [], []),
    ],
)
def test_the_tokens_of_a_word_are_one_group(
    text: str, offsets: list[tuple[int, int]], groups: list[range]
) -> None:
    assert group_by_word(text, offsets) == groups
