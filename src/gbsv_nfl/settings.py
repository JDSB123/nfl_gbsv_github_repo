"""Environment-only configuration; secrets are never given defaults."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    the_odds_api_key: SecretStr | None = None
    virtual_crossing_api_key: SecretStr | None = None
    gbsv_nfl_data_dir: Path = Path("./data")
    gbsv_nfl_env: str = "dev"
    log_level: str = "INFO"
    gbsv_nfl_enable_board_timer: bool = False
    gbsv_nfl_blob_container: str | None = None
    gbsv_nfl_enable_data_upload: bool = False
    hosted_capture_limit: int = 1
    hosted_picks_min_games_covered: int = 1
    hosted_picks_min_full_15_groups: int = 1
    hosted_picks_max_observation_age_hours: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()
