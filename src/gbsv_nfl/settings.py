"""Environment-only configuration; secrets are never given defaults."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gbsv_nfl.providers.the_odds_api import validate_regions


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    the_odds_api_key: SecretStr | None = None
    # Comma-separated Odds API regions. Default "us" preserves current quota cost.
    # Set to "us,us2,eu" to add premium US books (us2) and Pinnacle (eu, the
    # sharpest closing line) for fuller 15-cell book coverage and CLV benchmarking.
    # Quota cost scales with the number of regions requested.
    the_odds_api_regions: str = "us"
    virtual_crossing_api_key: SecretStr | None = None
    gbsv_nfl_data_dir: Path = Path("./data")
    gbsv_nfl_env: str = "dev"
    log_level: str = "INFO"
    gbsv_nfl_enable_board_timer: bool = False
    gbsv_nfl_blob_container: str | None = None
    gbsv_nfl_enable_data_upload: bool = False
    gbsv_nfl_unlock_staking: bool = False
    hosted_capture_limit: int = 1
    hosted_picks_min_games_covered: int = 1
    hosted_picks_min_full_15_groups: int = 1
    hosted_picks_max_observation_age_hours: int = 8
    hosted_picks_max_prediction_age_hours: int = 168
    hosted_picks_min_rows_per_required_target: int = 100
    hosted_picks_min_distinct_games_per_required_target: int = 100
    hosted_picks_required_fg_targets: str | None = None
    hosted_picks_required_1h_targets: str | None = None
    hosted_picks_required_1q_targets: str | None = None

    @field_validator("the_odds_api_regions")
    @classmethod
    def _validate_regions(cls, value: str) -> str:
        return validate_regions(value)


@lru_cache
def get_settings() -> Settings:
    return Settings()
