"""Canonical Odds API bookmaker keys. Class is a prior, not a sharpness proof."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from importlib import resources


class BookClass(StrEnum):
    SHARP = "sharp"
    SQUARE = "square"
    EXCHANGE = "exchange"
    REDUCED_JUICE = "reduced_juice"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CanonicalBookmaker:
    key: str
    region: str
    book_class: BookClass
    name: str


_BOOKS: dict[str, CanonicalBookmaker] | None = None
LIVE_REGIONS = "us,eu"
HISTORICAL_REGIONS = "us"


def _load() -> dict[str, CanonicalBookmaker]:
    global _BOOKS
    if _BOOKS is not None:
        return _BOOKS
    payload = json.loads(resources.read_text("gbsv_nfl.canonical", "bookmakers.json"))
    books: dict[str, CanonicalBookmaker] = {}
    for row in payload["books"]:
        book = CanonicalBookmaker(
            key=str(row["key"]),
            region=str(row["region"]),
            book_class=BookClass(row["class"]),
            name=str(row["name"]),
        )
        if book.key in books:
            raise RuntimeError(f"duplicate bookmaker key: {book.key}")
        books[book.key] = book
    _BOOKS = books
    return books


def resolve_bookmaker(key: str) -> CanonicalBookmaker:
    """Known keys resolve; unknown provider keys stay explicit UNKNOWN, never guessed as sharp."""
    loaded = _load()
    if key in loaded:
        return loaded[key]
    return CanonicalBookmaker(key=key, region="unknown", book_class=BookClass.UNKNOWN, name=key)


def book_class(key: str) -> BookClass:
    return resolve_bookmaker(key).book_class


def preferred_book_keys(keys: set[str]) -> tuple[str, ...]:
    """Prefer sharp, then reduced-juice, else all keys. Unknown keys are never preferred."""
    ordered = (
        BookClass.SHARP,
        BookClass.REDUCED_JUICE,
    )
    for candidate_class in ordered:
        matched = tuple(sorted(key for key in keys if book_class(key) is candidate_class))
        if matched:
            return matched
    known = tuple(sorted(key for key in keys if book_class(key) is not BookClass.UNKNOWN))
    if known:
        return known
    return tuple(sorted(keys))
