"""A rule's matches become spans when they pass its validator. All numbers are made up."""

from typing import Any

import pytest
import yaml

from token_classification.records import Record, Span
from token_classification.rules.predictor import load
from token_classification.use_case import InvalidSettings

CLASSES = ["CARD", "IBAN", "PHONE"]
# The patterns of the example in docs/spec/rules-and-baselines.md.
RULES = yaml.safe_load(r"""
- name: card_number
  label: CARD
  pattern: '\b[2-6](?:[ -]?\d){12,18}\b'
  validator: luhn
  score: 0.9
- name: iban
  label: IBAN
  pattern: '\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b'
  validator: iban
  score: 1
- name: phone
  label: PHONE
  pattern: '(?<![\w+])\+?\(?\d(?:[ .()-]{0,2}\d){6,14}\b'
  validator: phone
  region: GB
  score: 0.6
""")


def find(text: str, rules: list[dict[str, Any]] = RULES) -> list[tuple[str, str]]:
    """Return the class and the characters of each span the rules find in the text."""
    (spans,) = load(None, {"rules": rules}, CLASSES).predict([Record("a", text)])
    return [(span.label, text[span.start : span.end]) for span in spans]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Card 4111 1111 1111 1111 is mine.", [("CARD", "4111 1111 1111 1111")]),
        ("5500-0000-0000-0004", [("CARD", "5500-0000-0000-0004")]),
        ("Pay GB82 WEST 1234 5698 7654 32.", [("IBAN", "GB82 WEST 1234 5698 7654 32")]),
        ("DE89370400440532013000", [("IBAN", "DE89370400440532013000")]),
        ("Call +1 650-253-0000 now", [("PHONE", "+1 650-253-0000")]),
        ("Call (020) 7946 0018.", [("PHONE", "(020) 7946 0018")]),
        ("Call 020.7946.0018.", [("PHONE", "020.7946.0018")]),
        # A number with others beside it.
        ("4111 1111 1111 1111 12/27", [("CARD", "4111 1111 1111 1111")]),
        ("Card 4111 1111 1111 1111 123 cvv", [("CARD", "4111 1111 1111 1111")]),
        (
            "DE89 3704 0044 0532 0130 00 EUR 500",
            [("IBAN", "DE89 3704 0044 0532 0130 00")],
        ),
        ("2024-01-15 07911 123456", [("PHONE", "07911 123456")]),
        (
            "020 7946 0018 07911 123456 (2 lines)",
            [("PHONE", "020 7946 0018"), ("PHONE", "07911 123456")],
        ),
        ("41111111111111111", []),  # a run of digits is not cut
        # Look-alikes: the right form, and a wrong check digit, country or number.
        ("Order 4111 1111 1111 1112", []),
        ("DE88370400440532013000", []),
        ("XX82WEST12345698765432", []),
        ("Ticket 1234567", []),
        ("+999 650 253 0000", []),
        ("", []),
    ],
)
def test_a_number_is_found_when_its_validator_passes(
    text: str, found: list[tuple[str, str]]
) -> None:
    assert find(text) == found


def test_a_phone_number_without_a_country_code_needs_the_rules_region() -> None:
    no_region = {key: value for key, value in RULES[2].items() if key != "region"}
    assert find("(020) 7946 0018 or +44 20 7946 0018", [no_region]) == [
        ("PHONE", "+44 20 7946 0018")
    ]


def test_a_card_number_with_no_break_spaces_is_found() -> None:
    number = "4111\u00a01111\u20111111\u00a01111"
    rule = RULES[0] | {"pattern": r"\d(?:\W?\d){12,18}"}
    assert find(number, [rule]) == [("CARD", number)]


def test_of_two_rules_that_overlap_the_higher_score_is_kept() -> None:
    digits = {"name": "digits", "label": "PHONE", "pattern": r"\d+", "score": 0.5}
    word = {"name": "word", "label": "CARD", "pattern": r"\w+", "score": 0.4}
    assert find("a1 22", [word, digits]) == [("PHONE", "1"), ("PHONE", "22")]
    word["score"] = 0.5  # on a tie the longer one
    assert find("a1 22", [digits, word])[0] == ("CARD", "a1")


def test_each_record_has_its_own_spans_with_the_rules_score() -> None:
    rule = {"name": "a", "label": "CARD", "pattern": "x*", "score": 0.4}
    records = [Record("a", "x yxx"), Record("b", "none")]
    found = load(None, {"rules": [rule]}, CLASSES).predict(records)
    assert found == [[Span(0, 1, "CARD", 0.4), Span(3, 5, "CARD", 0.4)], []]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"label": "NAME"}, "the rule card_number: its label NAME is not a class"),
        ({"pattern": "("}, "card_number: its pattern is not a regular expression"),
        ({"pattern": "a{99999999999999}"}, "its pattern is not a regular expression"),
        ({"validator": "lunh"}, "its validator lunh is not one of luhn, iban, phone"),
        ({"region": "GB"}, "a region goes with the validator phone"),
        ({"validator": "phone", "region": "UK"}, "its region UK is not a country's"),
        ({"score": float("nan")}, "its score is not a finite number"),
        ({"flags": "i"}, "unknown key: flags"),
    ],
)
def test_a_rule_with_a_mistake_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(InvalidSettings, match=message):
        load(None, {"rules": [RULES[0] | change]}, CLASSES)


def test_settings_with_no_rules_are_refused() -> None:
    with pytest.raises(InvalidSettings, match="at least one rule"):
        load(None, {"rules": []}, CLASSES)
