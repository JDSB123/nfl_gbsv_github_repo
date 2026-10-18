"""Environment-only configuration; secrets are never given defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gbsv_nfl.providers.the_odds_api import validate_regions


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    the_odds_api_key: SecretStr | None = None
    # Comma-separated Odds API regions. Default "us,eu" includes Pinnacle (the sharpest
    # closing line in eu region) for CLV benchmarking. Add "us2" for premium US books.
    # Quota cost scales with the number of regions requested (~2x for us,eu vs us alone).
    the_odds_api_regions: str = "us,eu"

    # Backward-compatible Visual Crossing key: accepts both correct and legacy names
    virtual_crossing_api_key: SecretStr | None = None

    # Scheduled odds ingestion configuration
    scheduled_odds_ingestion_enabled: bool = False
    scheduled_odds_opening_offset_hours: int = 168  # 7 days before kickoff
    scheduled_odds_daily_offset_hours: int = 168  # Daily captures start 7 days out
    scheduled_odds_daily_from_hours: int = 48  # Daily captures until 48h before kickoff
    scheduled_odds_frequent_offset_hours: int = 48  # Frequent captures start 48h out
    scheduled_odds_frequent_from_hours: int = 1  # Frequent captures until 1h before kickoff
    scheduled_odds_frequent_interval_minutes: int = 60  # Every 60 minutes during frequent window
    scheduled_odds_closing_offset_minutes: int = 30  # Closing snapshot 30min before kickoff
    scheduled_odds_max_events_per_run: int = 16  # Max events per scheduled run

    # Weather ingestion configuration
    weather_ingestion_enabled: bool = False
    weather_venue_limit_per_run: int = 10  # Max venues per scheduled weather fetch

    # Enhanced odds capture configuration
    odds_capture_enable_alternates: bool = True
    odds_capture_enable_sharp_batch: bool = True
    odds_capture_enable_exchange_batch: bool = True
    # Storage only (raw payloads -> blob), never score-model inputs. Captured in the
    # T-24h window (22-26h before any kickoff) and at forced
    # pregame checkpoints, us region only, to bound quota (~250 credits/event).
    odds_capture_enable_player_props: bool = True
    # Extra named-book fetch (us2: ESPN BET/Fliff/Hard Rock/Bally/betPARX) for the tackle
    # Under prop layers only; ~2 credits per event per props capture.
    odds_capture_tackle_extra_books: bool = True
    # BetsAPI bet365 prematch props snapshot (raw storage only), same checkpoints.
    betsapi_props_capture_enabled: bool = True
    betsapi_token: SecretStr | None = None
    betsapi_props_max_events: int = 20

    # Market signal features (switched off by default)
    market_signals_enabled: bool = False  # Enable for walk-forward backtest evaluation
    market_signals_steam_window_minutes: float = 15.0
    market_signals_min_steam_bookmakers: int = 3

    # Quota guardrails
    odds_api_quota_warning_threshold: int = 1000  # Warn when remaining < threshold
    odds_api_quota_stop_threshold: int = 100  # Stop captures when remaining < threshold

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
    weather_venue_limit: int | None = None  # None = unlimited; set to limit weather API budget

    # SQL observation store migration settings
    store_backend: str = "sqlite"  # sqlite | dual | sql
    sql_server_name: str | None = None
    sql_database_name: str | None = None

    @field_validator("the_odds_api_regions")
    @classmethod
    def _validate_regions(cls, value: str) -> str:
        return validate_regions(value)

    @model_validator(mode="after")
    def _apply_legacy_key_names(self) -> Self:
        """Backward-compatible fallback: accept legacy 'virtual-crossing-api-key' typo.

        The deployed Key Vault secret was named 'virtual-crossing-api-key' (with hyphens)
        but the environment variable should be VISUAL_CROSSING_API_KEY (correct provider name).
        Accept both forms for zero-downtime migration.
        """
        import os

        if self.virtual_crossing_api_key is None:
            legacy = os.environ.get("VIRTUAL_CROSSING_API_KEY")
            if legacy:
                self.virtual_crossing_api_key = SecretStr(legacy)

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
