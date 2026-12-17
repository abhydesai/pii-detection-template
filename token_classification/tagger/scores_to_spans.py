"""Turns the encoder's scores for a record's windows into spans."""

from collections.abc import Sequence

import numpy as np

from token_classification.records import Span
from token_classification.tagger.span_tags import settle_ends
from token_classification.tagger.windows import EncodedRecord
from token_classification.tagger.words import group_by_word


def join_window_scores(
    encoded: EncodedRecord, window_scores: Sequence[np.ndarray]
) -> np.ndarray:
    """Return one row of scores per text token, from the window that counts the token.

    Each window's scores have a row per position of its input, and may have more rows
    after them for padding.
    """
    rows = [
        scores[window.counted_positions]
        for window, scores in zip(encoded.windows, window_scores, strict=True)
    ]
    return np.concatenate(rows)


def scores_to_spans(
    text: str,
    offsets: Sequence[tuple[int, int]],
    scores: np.ndarray,
    tags: Sequence[str],
) -> list[Span]:
    """Return the spans of the text's most probable classes, in order and apart.

    `scores` has a row per token and a column per tag, before the softmax. `tags` are
    those of `tag_names`. Each word is decided whole, from the mean probabilities of its
    tokens, so a span never holds a part of one. A span's score is the mean over its
    words of the probability of its class, `B-` and `I-` together.
    """
    if not offsets:
        return []
    probabilities = _softmax(scores)
    # A run is a class, its tokens, and the probability of the class in each word.
    runs: list[tuple[str, range, list[float]]] = []
    previous = None  # the class of the word before, if it has one
    for tokens in group_by_word(text, offsets):
        mean = probabilities[tokens.start : tokens.stop].mean(axis=0)
        by_class = mean[1::2] + mean[2::2]  # `B-` and `I-`, which are side by side
        best = int(by_class.argmax())
        if mean[0] >= by_class[best]:
            previous = None
            continue
        begin, inside = 1 + 2 * best, 2 + 2 * best
        label = tags[begin].removeprefix("B-")
        # A token of whitespace can be in a span, and is no word of its score.
        characters = text[offsets[tokens.start][0] : offsets[tokens.stop - 1][1]]
        score = [float(by_class[best])] if characters.strip() else []
        first = probabilities[tokens.start]
        if label == previous and first[inside] >= first[begin]:
            _, earlier, found = runs[-1]
            joined = range(earlier.start, tokens.stop)
            runs[-1] = (label, joined, [*found, *score])
        else:
            runs.append((label, tokens, score))
        previous = label
    spans: list[Span] = []
    for label, tokens, found in runs:
        # Some tokenizers give two tokens characters that overlap. What an earlier span
        # holds is left out here, so that two spans never overlap.
        taken = spans[-1].end if spans else 0
        start = max(offsets[tokens.start][0], taken)
        start, end = settle_ends(text, start, offsets[tokens.stop - 1][1])
        if start < end and found:
            spans.append(Span(start, end, label, min(float(np.mean(found)), 1.0)))
    return spans


def _softmax(scores: np.ndarray) -> np.ndarray:
    raised = np.exp(scores - scores.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)
