"""Turns the encoder's scores for a record's windows into spans."""

from collections.abc import Sequence

import numpy as np

from token_classification.records import Span
from token_classification.tagger.span_tags import settle_ends
from token_classification.tagger.windows import EncodedRecord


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
    """Return the spans of the text's highest-scoring tags, in order and apart.

    `scores` has a row per token and a column per tag, before the softmax. A span's score
    is the mean over its tokens of the probability of its class, `B-` and `I-` together. A
    token whose characters an earlier span holds is left out of the mean.
    """
    if not offsets:
        return []
    probabilities = _softmax(scores)
    runs: list[tuple[str, list[int]]] = []
    previous = None  # the class of the token before, if it has one
    for token, best in enumerate(scores.argmax(axis=1).tolist()):
        prefix, _, label = tags[best].partition("-")
        if prefix == "I" and previous == label:
            runs[-1][1].append(token)
        elif prefix != "O":
            runs.append((label, [token]))
        previous = None if prefix == "O" else label
    spans: list[Span] = []
    for label, tokens in runs:
        # Several tokens can stand for one character, such as an emoji. What an earlier
        # span holds is left out here, so that two spans never overlap.
        taken = spans[-1].end if spans else 0
        start = max(offsets[tokens[0]][0], taken)
        start, end = settle_ends(text, start, offsets[tokens[-1]][1])
        if start >= end:
            continue
        # A token whose characters an earlier span holds is no token of this one.
        kept = [token for token in tokens if offsets[token][1] > taken]
        columns = [tags.index(f"{prefix}-{label}") for prefix in "BI"]
        score = probabilities[np.ix_(kept, columns)].sum(axis=1).mean()
        spans.append(Span(start, end, label, min(float(score), 1.0)))
    return spans


def _softmax(scores: np.ndarray) -> np.ndarray:
    raised = np.exp(scores - scores.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)
