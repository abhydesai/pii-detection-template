"""Windows cover a text of any length, and count each of its tokens once."""

import pytest
from tokenizers import processors

from tests.tiny_tokenizers import KINDS, TEXTS, tiny_tokenizer
from token_classification.records import InvalidRecord, Record
from token_classification.tagger.windows import RecordEncoder
from token_classification.use_case import InvalidSettings

QUESTION = "Who is named?"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("question", [None, QUESTION])
@pytest.mark.parametrize("overlap", [1, 5, 8])
@pytest.mark.parametrize("copies", [0, 1, 4])
def test_windows_hold_the_whole_text_and_count_each_token_once(
    kind: str, question: str | None, overlap: int, copies: int
) -> None:
    tokenizer = tiny_tokenizer(kind)
    text = " ".join(TEXTS * copies)
    whole = tokenizer.encode(text, add_special_tokens=False)
    encoder = RecordEncoder(tokenizer, window_tokens=40, overlap_tokens=overlap)
    encoded = encoder.encode(Record("a", text, question))

    assert encoded.offsets == whole.offsets
    assert len(encoded.windows) > 1 or copies < 4
    counted = [token for window in encoded.windows for token in window.counted]
    assert counted == list(range(len(whole.ids)))
    for window in encoded.windows:
        assert len(window.input_ids) == len(window.type_ids) <= 40
        position = window.text_position
        text_ids = window.input_ids[position : position + len(window.tokens)]
        assert text_ids == whole.ids[window.tokens.start : window.tokens.stop]
        assert set(window.counted) <= set(window.tokens)


def test_a_shared_token_is_counted_where_it_is_furthest_from_the_cut() -> None:
    encoder = RecordEncoder(tiny_tokenizer("wordpiece"), 22, overlap_tokens=5)
    first, second, *_ = encoder.encode(Record("a", " ".join(TEXTS))).windows
    assert (first.tokens, second.tokens) == (range(20), range(15, 35))
    # Of the shared tokens 15 to 19, the middle one is as far from both cuts.
    assert first.counted == range(18)
    assert second.counted.start == 18


def test_the_question_comes_before_the_text_in_every_window() -> None:
    tokenizer = tiny_tokenizer("wordpiece")
    asked = tokenizer.encode(QUESTION).ids  # with the special token at each end
    encoder = RecordEncoder(tokenizer, window_tokens=40, overlap_tokens=5)
    encoded = encoder.encode(Record("a", " ".join(TEXTS), QUESTION))
    for window in encoded.windows:
        assert window.text_position == len(asked)
        assert window.input_ids[: len(asked)] == asked


def test_a_question_that_leaves_too_little_room_is_refused() -> None:
    tokenizer = tiny_tokenizer("wordpiece")
    asked = len(tokenizer.encode(QUESTION, add_special_tokens=False).ids)
    record = Record("long", "Ann.", QUESTION)
    exact = asked + 3 + 2 * 5  # three special tokens, and twice the overlap
    assert RecordEncoder(tokenizer, exact, 5).encode(record).windows
    with pytest.raises(InvalidRecord, match="'long': its question leaves 9 of"):
        RecordEncoder(tokenizer, exact - 1, 5).encode(record)


def test_a_later_window_gives_its_tokens_the_characters_of_the_whole_text() -> None:
    tokenizer = tiny_tokenizer("byte_level_bpe")
    # This setting leaves the space before a word in the first token of each input.
    tokenizer.post_processor = processors.RobertaProcessing(
        ("</s>", 3), ("<s>", 2), trim_offsets=True, add_prefix_space=True
    )
    text = " ".join(TEXTS * 4)
    whole = tokenizer.encode(text).offsets[1:-1]
    for window in range(40, 60):
        encoder = RecordEncoder(tokenizer, window, overlap_tokens=1)
        assert encoder.encode(Record("a", text)).offsets == whole


@pytest.mark.parametrize(("window", "overlap"), [(11, 5), (3, 1)])
def test_a_window_without_room_for_twice_the_overlap_is_refused(
    window: int, overlap: int
) -> None:
    with pytest.raises(InvalidSettings, match="window_tokens"):
        RecordEncoder(tiny_tokenizer("wordpiece"), window, overlap)


@pytest.mark.parametrize("overlap", [0, -1])
def test_an_overlap_below_one_token_is_refused(overlap: int) -> None:
    with pytest.raises(InvalidSettings, match="^overlap_tokens must be 1 or more"):
        RecordEncoder(tiny_tokenizer("wordpiece"), 40, overlap)


def test_the_tokenizer_given_is_not_changed() -> None:
    tokenizer = tiny_tokenizer("wordpiece")
    before = tokenizer.to_str()
    RecordEncoder(tokenizer, 20, 5).encode(Record("a", " ".join(TEXTS)))
    assert tokenizer.to_str() == before
