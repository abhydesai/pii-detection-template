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
    # A run is a class, and the start, the end and the probability of the class of each
    # of its words.
    runs: list[tuple[str, list[tuple[int, int, float]]]] = []
    previous = None  # the class of the word before, if it has one
    for tokens in group_by_word(text, offsets):
        start, end = offsets[tokens.start][0], offsets[tokens.stop - 1][1]
        if not text[start:end].strip():
            continue  # whitespace is no word, so it neither has a class nor ends a span
        mean = probabilities[tokens.start : tokens.stop].mean(axis=0)
        by_class = mean[1::2] + mean[2::2]  # `B-` and `I-`, which are side by side
        best = int(by_class.argmax())
        if mean[0] >= by_class[best]:
            previous = None
            continue
        begin, inside = 1 + 2 * best, 2 + 2 * best
        label = tags[begin].removeprefix("B-")
        first = probabilities[tokens.start]
        if label != previous or first[inside] < first[begin]:
            runs.append((label, []))
        runs[-1][1].append((start, end, float(by_class[best])))
        previous = label
    spans: list[Span] = []
    for label, words in runs:
        # Some tokenizers give two tokens characters that overlap. What an earlier span
        # holds is left out here, so that two spans never overlap.
        taken = spans[-1].end if spans else 0
        start, end = settle_ends(text, max(words[0][0], taken), words[-1][1])
        if start < end:
            score = np.mean([score for _, word_end, score in words if word_end > taken])
            spans.append(Span(start, end, label, min(float(score), 1.0)))
    return spans


def _softmax(scores: np.ndarray) -> np.ndarray:
    raised = np.exp(scores - scores.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)
