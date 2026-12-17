"""The timing leaves the warm-up out, and groups the records by length."""

from collections.abc import Sequence

from token_classification.records import Record, Span
from token_classification.tagger.timing import WARM_UP_RECORDS, summarize, time_each


class SlowAtFirst:
    """Takes 100 seconds of its own clock for each warm-up record, and then 2."""

    def __init__(self) -> None:
        self.now = 0.0
        self.seen: list[Record] = []

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        self.now += 100 if len(self.seen) < WARM_UP_RECORDS else 2
        self.seen.extend(records)
        return [[] for _ in records]


def test_each_record_is_timed_alone_after_the_warm_up() -> None:
    records = [Record(str(number), "Ann", None, ()) for number in range(30)]
    predictor = SlowAtFirst()
    assert time_each(predictor, records, lambda: predictor.now) == [2.0] * 30
    in_order = [record.id for record in records]
    seen = [record.id for record in predictor.seen]
    assert seen == in_order[:WARM_UP_RECORDS] + in_order
    assert all(record.spans is None for record in predictor.seen)


def test_the_times_are_summarized_by_length_of_text() -> None:
    lengths = [100] * 101 + [101, 1_000, 1_001, 10_000, 10_001]
    seconds = [number / 1000 for number in range(101)] + [0.5, 0.5, 2.0, 2.0, 3.0]
    assert summarize(lengths, seconds) == {
        "up to 100": {"records": 101, "median_ms": 50.0, "95th_percentile_ms": 95.0},
        "up to 1000": {"records": 2, "median_ms": 500.0, "95th_percentile_ms": 500.0},
        "up to 10000": {
            "records": 2,
            "median_ms": 2000.0,
            "95th_percentile_ms": 2000.0,
        },
        "over 10000": {"records": 1, "median_ms": 3000.0, "95th_percentile_ms": 3000.0},
    }
