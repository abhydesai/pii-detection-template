"""Checks whether a matched text is well formed as a card number, an IBAN or a phone."""

from collections.abc import Callable

import phonenumbers
from stdnum import iban, luhn
from stdnum.util import clean


def is_card_number(text: str, region: str | None = None) -> bool:
    """Return whether the digits pass the check that card numbers have at their end.

    How many digits there are, and which, is left to the rule's pattern.
    """
    return luhn.is_valid(clean(text, " -"))  # it knows the other spaces and dashes too


def is_iban(text: str, region: str | None = None) -> bool:
    """Return whether the text has an IBAN's check digits and its country's form."""
    return iban.is_valid(text)


def is_phone_number(text: str, region: str | None = None) -> bool:
    """Return whether the number is one that its country gives out.

    `region` is the country of a number written without `+` and its country's code.
    Without a region such a number is refused. An extension and letters in place of digits
    are taken as `phonenumbers` takes them.
    """
    try:
        return phonenumbers.is_valid_number(phonenumbers.parse(text, region))
    except phonenumbers.NumberParseException:
        return False


VALIDATORS: dict[str, Callable[[str, str | None], bool]] = {
    "luhn": is_card_number,
    "iban": is_iban,
    "phone": is_phone_number,
}
REGIONS = phonenumbers.SUPPORTED_REGIONS
