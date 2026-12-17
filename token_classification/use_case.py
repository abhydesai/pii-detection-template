"""Reads a use case's settings and loads the functions the settings name."""

import importlib
import importlib.util
import math
import re
import sys
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import ModuleType, UnionType
from typing import Any, get_args, get_origin, get_type_hints

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PARTS = ("train", "development", "test")
DROP = "drop"  # in a label map: the label's spans are left out


class InvalidSettings(ValueError):
    """Settings that cannot be used, with the key and what is wrong with it."""


@dataclass(frozen=True)
class DatasetSettings:
    """One dataset: how it is read, where it comes from and how it is split."""

    name: str
    reader: str
    licence: str
    split: str
    label_map: dict[str, str]
    source: str | None = None  # None: its files are already in `data/<name>/`
    sha256: str | None = None  # of the file downloaded from `source`
    seed: int = 1  # with a split by group
    shares: dict[str, float] | None = None  # with a split by group, one per part


@dataclass(frozen=True)
class PredictorSettings:
    """The functions that fit and load the predictor, and the settings they get."""

    load: str
    fit: str | None = None  # None: the predictor has no fit, as rules have none
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationSettings:
    """What Evaluate needs beside the scorer."""

    resamples: int = 1000  # for the intervals
    characters_around: int = 30  # in `errors.jsonl`. 0: the file holds no text


@dataclass(frozen=True)
class RemoteSettings:
    """The computer a remote fit rents."""

    card: str  # as the provider names it
    hours: float  # after which the pod ends itself, whatever it is doing


@dataclass(frozen=True)
class UseCase:
    """The settings of a use case."""

    name: str
    classes: tuple[str, ...]
    has_question: bool
    datasets: tuple[DatasetSettings, ...]
    predictor: PredictorSettings
    scorer: str
    evaluation: EvaluationSettings = EvaluationSettings()
    remote: RemoteSettings | None = None  # None: it is not fitted on a rented GPU


class _SettingsLoader(yaml.SafeLoader):
    """Reads YAML, refusing a repeated key and taking `5e-5` as a number."""

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        """Return the mapping as written; PyYAML would keep the last of two equal keys.

        Keys are compared as they are read, so `1` and `01` are equal. They are checked
        here, before a `<<` adds those of another mapping, which a written key may
        override. This covers the keys a settings file has. It does not try to cover every
        way YAML can write one.
        """
        node = super().compose_mapping_node(anchor)
        keys = [
            key.value
            if key.tag == "tag:yaml.org,2002:merge"  # `<<`, which is not a value
            else self.construct_object(key, deep=True)
            for key, _ in node.value
        ]
        if repeated := [str(key) for key in keys if keys.count(key) > 1]:
            raise InvalidSettings(f"the key {repeated[0]} is written twice")
        return node


# PyYAML reads a number with an exponent and no dot as text.
_SettingsLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^[-+]?\d+[eE][-+]?\d+$"), list("-+0123456789")
)


def load_use_case(folder: Path) -> UseCase:
    """Return the settings in the folder's `settings.yaml`.

    This refuses the usual mistakes: a wrong, missing or repeated key, a value of the
    wrong type, and values that disagree. It does not try to cover every possible file.
    """
    path = folder / "settings.yaml"
    try:
        settings = yaml.load(path.read_text("utf-8"), _SettingsLoader)
        use_case = build_settings(UseCase, settings, "settings")
        _check(use_case)
    except (yaml.YAMLError, InvalidSettings) as error:
        raise InvalidSettings(f"{path}: {error}") from error
    return use_case


def load_function(reference: str, use_case_folder: Path) -> Callable[..., Any]:
    """Return the function a setting such as `reader.py:read_toy` names.

    The file is looked up in the use case folder first and then from the repo's root.
    This covers a setting with a mistake in the file or in the function. It does not try
    to cover every possible path.
    """
    file_name, _, function_name = reference.partition(":")
    if not file_name.endswith(".py") or not function_name:
        raise InvalidSettings(f"{reference!r} is not a file and a function, as in a.py:b")
    for folder in (use_case_folder, REPO_ROOT):
        if (folder / file_name).is_file():
            function = getattr(_load_module(folder / file_name), function_name, None)
            if not callable(function):
                raise InvalidSettings(f"{folder / file_name} has no {function_name}")
            return function
    raise InvalidSettings(f"{file_name} is not in {use_case_folder} or {REPO_ROOT}")


def _load_module(path: Path) -> ModuleType:
    path = path.resolve()
    package = Path(__file__).resolve().parent
    if path.is_relative_to(package):
        # A file of the pipeline is imported by its name, so it exists only once.
        return importlib.import_module(
            ".".join(path.relative_to(package.parent).with_suffix("").parts)
        )
    name = f"use_cases.{path.parent.name}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise InvalidSettings(f"{path} cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # where a dataclass in the file looks itself up
    spec.loader.exec_module(module)
    return module


def _check(use_case: UseCase) -> None:
    """Refuse values of the right type that nothing could run with."""
    _check_classes(use_case.classes)
    names = [dataset.name for dataset in use_case.datasets]
    if not names or len(set(names)) < len(names):
        raise InvalidSettings("datasets must hold at least one, each with its own name")
    if use_case.evaluation.resamples < 100:
        raise InvalidSettings("evaluation.resamples must be at least 100")
    if use_case.evaluation.characters_around < 0:
        raise InvalidSettings("evaluation.characters_around cannot be below 0")
    if use_case.remote is not None and not 0 < use_case.remote.hours < math.inf:
        raise InvalidSettings("remote.hours must be a number above 0")
    if use_case.remote is not None and not use_case.remote.card.strip():
        raise InvalidSettings("remote.card must name a card")
    for dataset in use_case.datasets:
        _check_dataset(dataset, use_case.classes)


def _check_classes(classes: tuple[str, ...]) -> None:
    if not classes or len(set(classes)) < len(classes):
        raise InvalidSettings("classes must hold at least one class, and each one once")
    if not all(name.strip() for name in classes):
        raise InvalidSettings("a class must have a name")
    if DROP in classes:
        raise InvalidSettings(f"a class cannot be named {DROP!r}")


def _check_dataset(dataset: DatasetSettings, classes: tuple[str, ...]) -> None:
    where = f"dataset {dataset.name}"
    for label, target in dataset.label_map.items():
        if target != DROP and target not in classes:
            problem = f"label_map gives {label} the class {target}, which is not one"
            raise InvalidSettings(f"{where}: {problem}")
    if (dataset.source is None) != (dataset.sha256 is None):
        raise InvalidSettings(f"{where}: source and sha256 go together")
    if dataset.split not in ("official", "by_group"):
        raise InvalidSettings(f"{where}: split must be official or by_group")
    if (dataset.split == "by_group") != (dataset.shares is not None):
        raise InvalidSettings(f"{where}: shares go with a split by_group, and only there")
    if dataset.shares is not None:
        shares = dataset.shares
        adds_up = math.isclose(sum(shares.values()), 1)
        if set(shares) != set(PARTS) or min(shares.values()) <= 0 or not adds_up:
            problem = f"shares must give {', '.join(PARTS)} a share each, adding up to 1"
            raise InvalidSettings(f"{where}: {problem}")


def build_settings(kind: Any, value: Any, where: str) -> Any:
    """Return the value as the dataclass or the type `kind`, or refuse it.

    It knows the types the dataclasses above use, and no others. A predictor
    can read its own settings with it.
    """
    if is_dataclass(kind):
        return _build_dataclass(kind, value, where)
    if get_origin(kind) is UnionType:
        inner, _ = get_args(kind)  # always `<type> | None`
        return None if value is None else build_settings(inner, value, where)
    if get_origin(kind) is tuple:
        items = _typed(list, value, where)
        inner = get_args(kind)[0]
        return tuple(
            build_settings(inner, item, f"{where}[{i}]") for i, item in enumerate(items)
        )
    if get_origin(kind) is dict:
        _, inner = get_args(kind)
        return {
            _typed(str, key, f"a key of {where}"): build_settings(
                inner, item, f"{where}.{key}"
            )
            for key, item in _typed(dict, value, where).items()
        }
    return value if kind is Any else _typed(kind, value, where)


def _build_dataclass(kind: Any, value: Any, where: str) -> Any:
    given = _typed(dict, value, where)
    hints = get_type_hints(kind)
    if unknown := [str(key) for key in given if key not in hints]:
        raise InvalidSettings(f"{where} has an unknown key: {', '.join(unknown)}")
    for item in fields(kind):
        has_default = item.default is not MISSING or item.default_factory is not MISSING
        if item.name not in given and not has_default:
            raise InvalidSettings(f"{where} has no {item.name}")
    return kind(
        **{
            key: build_settings(hints[key], item, f"{where}.{key}")
            for key, item in given.items()
        }
    )


def _typed(kind: type, value: Any, where: str) -> Any:
    if kind is float and type(value) is int:
        return float(value)
    # The exact type, since `true` is an `int` to Python.
    if type(value) is not kind:
        raise InvalidSettings(f"{where} must be a {kind.__name__}, not {value!r}")
    return value
