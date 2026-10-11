"""Settings must reject invalid Odds API regions at load time, not at call time."""

import pytest
from pydantic import ValidationError

from gbsv_nfl.settings import Settings


def test_regions_default_includes_eu_for_pinnacle_clv() -> None:
    assert Settings(the_odds_api_key=None).the_odds_api_regions == "us,eu"


def test_regions_are_normalized_at_load() -> None:
    settings = Settings(the_odds_api_key=None, the_odds_api_regions=" US , eu ")
    assert settings.the_odds_api_regions == "us,eu"


def test_invalid_region_rejected_at_load() -> None:
    with pytest.raises(ValidationError):
        Settings(the_odds_api_key=None, the_odds_api_regions="us,not_a_region")
