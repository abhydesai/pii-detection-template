"""A split by group keeps what belongs together on one side."""

import pytest

from token_classification.records import InvalidRecord, Record
from token_classification.split_by_group import split_by_group
from token_classification.use_case import InvalidSettings

SHARES = {"train": 0.8, "development": 0.1, "test": 0.1}
# 60 groups of one to three records, and 20 records that are each their own group.
RECORDS = [
    Record(f"{group}-{n}", f"Text {group}, {n}.", group=f"group-{group}")
    for group in range(60)
    for n in range(group % 3 + 1)
] + [Record(f"alone-{n}", f"Text alone, {n}.") for n in range(20)]


def test_every_record_lands_once_and_no_group_is_in_two_parts() -> None:
    parts = split_by_group(RECORDS, SHARES, seed=1)

    ids = [record.id for records in parts.values() for record in records]
    assert sorted(ids) == sorted(record.id for record in RECORDS)
    groups = [{r.group or r.id for r in records} for records in parts.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    for part, share in SHARES.items():
        assert len(parts[part]) == pytest.approx(share * len(RECORDS), abs=3)


def test_the_seed_decides_the_split() -> None:
    first = split_by_group(RECORDS, SHARES, seed=1)
    assert split_by_group(RECORDS, SHARES, seed=1) == first
    assert split_by_group(RECORDS, SHARES, seed=2) != first


def test_one_text_in_two_parts_is_refused_and_in_one_group_is_not() -> None:
    shares = {"train": 0.5, "test": 0.5}
    with pytest.raises(InvalidRecord, match="the same group"):
        split_by_group([Record("a", "Same."), Record("b", "Same.")], shares, seed=1)

    grouped = [Record("a", "Same.", group="g"), Record("b", "Same.", group="g")]
    parts = split_by_group([*grouped, Record("c", "Other.")], shares, seed=1)
    assert grouped in parts.values()


def test_a_record_with_no_group_is_not_put_in_a_group_named_as_its_id() -> None:
    records = [Record("a", "One."), Record("b", "Two.", group="a")]
    parts = split_by_group(records, {"train": 0.5, "test": 0.5}, seed=1)
    assert [len(part) for part in parts.values()] == [1, 1]


def test_every_part_gets_a_group_when_there_are_few() -> None:
    records = [Record(str(n), f"Text {n}.") for n in range(6)]
    parts = split_by_group(records, SHARES, seed=1)
    assert [len(part) for part in parts.values()] == [4, 1, 1]


def test_a_large_group_stays_whole_when_the_last_groups_fill_the_parts() -> None:
    large = [Record(f"large-{n}", f"Text {n}.", group="large") for n in range(3)]
    records = [*large, Record("b", "Two."), Record("c", "Three.")]
    for seed in range(6):
        parts = split_by_group(records, SHARES, seed)
        assert sorted(len(part) for part in parts.values()) == [1, 1, 3]
        assert large in parts.values()


def test_too_few_groups_to_fill_every_part_is_refused() -> None:
    with pytest.raises(InvalidSettings, match="2 groups are too few"):
        split_by_group([Record("a", "One."), Record("b", "Two.")], SHARES, seed=1)
