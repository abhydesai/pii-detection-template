"""Splits a dataset's records into parts, keeping each group in one part."""

import random
from collections.abc import Mapping, Sequence

from token_classification.records import InvalidRecord, Record
from token_classification.use_case import InvalidSettings


def split_by_group(
    records: Sequence[Record], shares: Mapping[str, float], seed: int
) -> dict[str, list[Record]]:
    """Return the records by part, each part near its share of them.

    The groups are shuffled with the seed, and each goes to the part that is furthest
    below its share at that point. The last groups go to the parts that are still empty,
    one each. A group that is large against the smallest part can leave the parts far from
    their shares. One text in two parts is refused, since a
    predictor would be scored on a text it was trained on.
    """
    groups: dict[tuple[str, str], list[Record]] = {}
    for record in records:
        groups.setdefault(record.group_key, []).append(record)
    names = list(groups)
    random.Random(seed).shuffle(names)
    if len(groups) < len(shares):
        raise InvalidSettings(
            f"{len(groups)} groups are too few to fill the parts {', '.join(shares)}"
        )
    parts: dict[str, list[Record]] = {part: [] for part in shares}
    for index, name in enumerate(names):
        empty = [part for part in shares if not parts[part]]
        # As many groups left as empty parts: each part has to take one.
        open_parts = empty if len(names) - index == len(empty) else shares
        part = max(open_parts, key=lambda p: shares[p] * len(records) - len(parts[p]))
        parts[part].extend(groups[name])
    _refuse_a_text_in_two_parts(parts)
    return parts


def _refuse_a_text_in_two_parts(parts: Mapping[str, Sequence[Record]]) -> None:
    first_use: dict[str, tuple[str, str]] = {}
    for part, records in parts.items():
        for record in records:
            other_part, other_id = first_use.setdefault(record.text, (part, record.id))
            if other_part != part:
                problem = (
                    f"its text, in the {part} part, is also that of record {other_id!r} "
                    f"in the {other_part} part; give the two the same group"
                )
                raise InvalidRecord(record.id, problem)
