"""A use case's settings load, and a mistake in them stops before anything runs."""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from token_classification.records import check_records
from token_classification.use_case import InvalidSettings, load_function, load_use_case

TOY = Path(__file__).parent / "use_cases" / "toy"


def write_settings(folder: Path, changes: dict[str, Any]) -> Path:
    """Write the toy settings with some values changed; a path such as a.0.b names one."""
    settings = copy.deepcopy(yaml.safe_load((TOY / "settings.yaml").read_text("utf-8")))
    for path, value in changes.items():
        *parents, last = path.split(".")
        target = settings
        for key in parents:
            target = target[int(key) if key.isdigit() else key]
        if value is None:
            del target[last]
        else:
            target[last] = value
    (folder / "settings.yaml").write_text(yaml.safe_dump(settings), "utf-8")
    return folder


def test_the_toy_use_case_loads_and_its_reader_returns_records_that_hold(
    tmp_path: Path,
) -> None:
    use_case = load_use_case(TOY)
    dataset = use_case.datasets[0]

    parts = load_function(dataset.reader, TOY)(TOY / "data" / dataset.name, tmp_path)

    assert use_case.classes == ("PERSON", "PLACE")
    assert list(parts) == ["train", "development", "test"]
    for records in parts.values():
        check_records(records, dataset.label_map, use_case.has_question)
    first = parts["test"][0]
    assert [first.text[s.start : s.end] for s in first.spans] == ["Rome", "Ann", "Rex"]


def test_a_split_by_group_takes_its_shares_and_the_seed_has_a_default(
    tmp_path: Path,
) -> None:
    shares = {"train": 0.8, "development": 0.1, "test": 0.1}
    changes = {"datasets.0.split": "by_group", "datasets.0.shares": shares}
    dataset = load_use_case(write_settings(tmp_path, changes)).datasets[0]
    assert (dataset.shares, dataset.seed) == (shares, 1)


def test_a_label_written_twice_in_the_label_map_is_refused(tmp_path: Path) -> None:
    settings = (TOY / "settings.yaml").read_text("utf-8")
    twice = settings.replace("PET: drop", "PET: drop, NAME: drop")
    (tmp_path / "settings.yaml").write_text(twice, "utf-8")
    with pytest.raises(InvalidSettings, match="NAME is written twice"):
        load_use_case(tmp_path)


@pytest.mark.parametrize(
    ("added", "key"),
    [
        ("names: {1: A, 01: B}", "1"),
        ("names: {a: &a {x: 1}, b: &b {x: 2}, c: {<<: *a, <<: *b}}", "<<"),
        ("names: {a: &a {x: 1, x: 2}, b: *a}", "x"),
        ("names: {a: {<<: &a {x: 1, x: 2}}}", "x"),
    ],
)
def test_a_key_written_twice_in_a_nested_mapping_is_refused(
    added: str, key: str, tmp_path: Path
) -> None:
    settings = (TOY / "settings.yaml").read_text("utf-8")
    twice = settings.replace("  settings:\n", f"  settings:\n    {added}\n")
    (tmp_path / "settings.yaml").write_text(twice, "utf-8")
    with pytest.raises(InvalidSettings, match=f"the key {key} is written twice"):
        load_use_case(tmp_path)


def test_a_key_written_beside_a_merged_mapping_overrides_it(tmp_path: Path) -> None:
    settings = (TOY / "settings.yaml").read_text("utf-8")
    merged = settings.replace(
        "  settings:\n",
        "  settings:\n"
        "    base: &base {epochs: 3, seed: 1}\n"
        "    longer: &longer {<<: *base, epochs: 5}\n"
        "    <<: *longer\n"
        "    seed: 2\n",
    )
    (tmp_path / "settings.yaml").write_text(merged, "utf-8")
    read = load_use_case(tmp_path).predictor.settings
    assert (read["epochs"], read["seed"]) == (5, 2)
    assert read["longer"] == {"epochs": 5, "seed": 1}


def test_a_number_with_an_exponent_and_no_dot_is_a_number(tmp_path: Path) -> None:
    settings = (TOY / "settings.yaml").read_text("utf-8")
    added = settings.replace("  settings:\n", "  settings:\n    learning_rate: 5e-5\n")
    (tmp_path / "settings.yaml").write_text(added, "utf-8")
    assert load_use_case(tmp_path).predictor.settings["learning_rate"] == 0.00005


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"clases": ["PERSON"]}, "unknown key: clases"),
        ({"datasets.0.lisence": "MIT"}, r"datasets\[0\] has an unknown key: lisence"),
        ({"scorer": None}, "has no scorer"),
        ({"has_question": "no"}, "has_question must be a bool"),
        ({"classes": "PERSON"}, "classes must be a list"),
        ({"classes": ["PERSON", "PERSON", "PLACE"]}, "each one once"),
        ({"classes": ["PERSON", "PLACE", ""]}, "a class must have a name"),
        ({"classes": ["PERSON", "PLACE", "drop"]}, "cannot be named"),
        ({"datasets": []}, "at least one"),
        ({"evaluation": {"resamples": 1}}, "at least 100"),
        ({"evaluation": {"characters_around": -1}}, "below 0"),
        ({"remote": {"card": " ", "hours": 1}}, "must name a card"),
        ({"remote": {"card": "small", "hours": 0}}, "a number above 0"),
        ({"datasets.0.seed": True}, "seed must be a int"),
        ({"datasets.0.label_map": {False: "PERSON"}}, "a key of .*label_map"),
        ({"datasets.0.label_map.NAME": "PRESON"}, "PRESON"),
        ({"datasets.0.source": "https://example.org/a.zip"}, "sha256 go together"),
        ({"datasets.0.sha256": "0" * 64}, "sha256 go together"),
        ({"datasets.0.split": "random"}, "official or by_group"),
        ({"datasets.0.split": "by_group"}, "shares go with"),
        ({"datasets.0.split": "by_group", "datasets.0.shares": {"train": 1}}, "a share"),
        (
            {
                "datasets.0.split": "by_group",
                "datasets.0.shares": {"train": 0.8, "development": 0.1, "test": 0.2},
            },
            "adding up to 1",
        ),
        (
            {
                "datasets.0.split": "by_group",
                "datasets.0.shares": {"train": -0.1, "development": 0.5, "test": 0.6},
            },
            "a share each",
        ),
    ],
)
def test_a_mistake_in_the_settings_is_refused_with_the_file_and_the_key(
    changes: dict[str, Any], problem: str, tmp_path: Path
) -> None:
    with pytest.raises(InvalidSettings, match=problem) as refused:
        load_use_case(write_settings(tmp_path, changes))
    assert str(tmp_path / "settings.yaml") in str(refused.value)


def test_a_function_is_looked_up_in_the_use_case_folder_and_then_in_the_repo(
    tmp_path: Path,
) -> None:
    (tmp_path / "reader.py").write_text("def read(folder):\n    return 'its own'\n")
    assert load_function("reader.py:read", tmp_path)(tmp_path) == "its own"

    reference = "token_classification/records.py:check_records"
    assert load_function(reference, tmp_path) is check_records


@pytest.mark.parametrize(
    ("reference", "problem"),
    [
        ("reader.py", "not a file and a function"),
        ("reader:read", "not a file and a function"),
        ("missing.py:read", "missing.py is not in"),
        ("reader.py:missing", "has no missing"),
    ],
)
def test_a_reference_to_no_function_is_refused(reference: str, problem: str) -> None:
    with pytest.raises(InvalidSettings, match=problem):
        load_function(reference, TOY)
