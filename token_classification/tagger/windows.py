"""Cuts a record into the inputs of the encoder, which takes a limited length."""

from dataclasses import dataclass

from tokenizers import Tokenizer

from token_classification.records import InvalidRecord, Record
from token_classification.use_case import InvalidSettings


@dataclass(frozen=True)
class Window:
    """One input of the encoder: the question, if any, and a stretch of the text.

    The text tokens of a record are numbered from 0. The window's input holds the tokens
    `tokens` from the position `text_position` on. Those it shares with a neighbour are
    counted in one of the two, so each token of the record is in one window's `counted`.
    """

    input_ids: list[int]
    type_ids: list[int]
    text_position: int
    tokens: range
    counted: range

    @property
    def counted_positions(self) -> slice:
        """Return where the input holds the tokens it counts."""
        shift = self.text_position - self.tokens.start
        return slice(self.counted.start + shift, self.counted.stop + shift)


@dataclass(frozen=True)
class EncodedRecord:
    """A record's windows, and the characters of each of its text tokens."""

    offsets: list[tuple[int, int]]
    windows: list[Window]


class RecordEncoder:
    """Encodes records as windows of at most `window_tokens`, special tokens included."""

    def __init__(
        self, tokenizer: Tokenizer, window_tokens: int, overlap_tokens: int
    ) -> None:
        # A copy, since the truncation is a setting of the tokenizer itself.
        self._tokenizer = Tokenizer.from_str(tokenizer.to_str())
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        self._window_tokens = window_tokens
        self._overlap_tokens = overlap_tokens
        # Without a shared token, a later window starts on a token whose characters some
        # tokenizers give as if it started the text, with the space before it.
        if overlap_tokens < 1:
            raise InvalidSettings(
                f"overlap_tokens must be 1 or more, and it is {overlap_tokens}"
            )
        if not self._leaves_enough(self._room(None)):
            raise InvalidSettings(
                f"a window_tokens of {window_tokens} leaves no room for twice the "
                f"overlap_tokens of {overlap_tokens}"
            )

    def encode(self, record: Record) -> EncodedRecord:
        """Return the record's windows, which together hold its whole text."""
        room = self._room(record.question)
        if not self._leaves_enough(room):
            problem = (
                f"its question leaves {max(room, 0)} of {self._window_tokens} tokens for "
                f"the text, fewer than twice the overlap of {self._overlap_tokens}"
            )
            raise InvalidRecord(record.id, problem)
        has_question = record.question is not None
        self._tokenizer.enable_truncation(
            self._window_tokens,
            stride=self._overlap_tokens,
            strategy="only_second" if has_question else "only_first",
        )
        if has_question:
            first = self._tokenizer.encode(record.question, record.text)
        else:
            first = self._tokenizer.encode(record.text)
        self._tokenizer.no_truncation()
        return self._join([first, *first.overflowing], text_sequence=int(has_question))

    def _join(self, encodings: list, text_sequence: int) -> EncodedRecord:
        offsets: list[tuple[int, int]] = []
        stretches = []
        for encoding in encodings:
            positions = [
                position
                for position, sequence in enumerate(encoding.sequence_ids)
                if sequence == text_sequence
            ]
            start = len(offsets) - self._overlap_tokens if stretches else 0
            new = positions[len(offsets) - start :]
            offsets.extend(encoding.offsets[position] for position in new)
            text_position = positions[0] if positions else 0
            stretches.append((text_position, range(start, len(offsets))))
        # A shared token is counted where it is furthest from the cut: the first half in
        # the earlier window, the second in the later one.
        half = (self._overlap_tokens + 1) // 2
        last = len(encodings) - 1
        windows = []
        for index, (encoding, (position, tokens)) in enumerate(
            zip(encodings, stretches, strict=True)
        ):
            first = tokens.start + (half if index > 0 else 0)
            end = tokens.stop
            if index < last:
                end -= self._overlap_tokens - half
            windows.append(
                Window(
                    encoding.ids, encoding.type_ids, position, tokens, range(first, end)
                )
            )
        return EncodedRecord(offsets, windows)

    def _room(self, question: str | None) -> int:
        """Return how many text tokens a window has beside the question."""
        room = self._window_tokens
        if question is None:
            return room - self._tokenizer.num_special_tokens_to_add(False)
        asked = self._tokenizer.encode(question, add_special_tokens=False)
        return room - self._tokenizer.num_special_tokens_to_add(True) - len(asked.ids)

    def _leaves_enough(self, room: int) -> bool:
        return room >= 2 * self._overlap_tokens
