"""The part of `tldextract` that is used here."""

from collections.abc import Sequence

from tldextract import tldextract as tldextract

class TLDExtract:
    def __init__(
        self, *, cache_dir: str | None, suffix_list_urls: Sequence[str]
    ) -> None: ...
