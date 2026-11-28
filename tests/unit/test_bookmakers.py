from gbsv_nfl.canonical.bookmakers import (
    BookClass,
    preferred_book_keys,
    resolve_bookmaker,
)


def test_pinnacle_is_sharp_and_preferred_over_square() -> None:
    assert resolve_bookmaker("pinnacle").book_class is BookClass.SHARP
    selected = preferred_book_keys({"draftkings", "fanduel", "pinnacle"})
    assert selected == ("pinnacle",)


def test_lowvig_is_reduced_juice_when_no_sharp() -> None:
    selected = preferred_book_keys({"draftkings", "lowvig", "fanduel"})
    assert selected == ("lowvig",)


def test_unknown_book_is_never_classified_sharp() -> None:
    book = resolve_bookmaker("sanitized-book")
    assert book.book_class is BookClass.UNKNOWN
    assert preferred_book_keys({"sanitized-book", "draftkings"}) == ("draftkings",)
