from pathlib import Path


def test_verify_script_falls_back_when_arm_hostname_is_empty() -> None:
    script = Path("scripts/ado/verify_postdeploy.sh").read_text(encoding="utf-8")
    assert "properties.defaultHostName" in script
    assert "azurewebsites.net" in script
    assert "AZURE_FUNCTION_NAME" in script
    assert "Unable to resolve default hostname" in script
    assert "AZURE_FUNCTION_ROUTE_PREFIX" in script
    assert "/predict?game_id=postdeploy-smoke" in script
    assert "/picks/today?season=2026&lookahead_hours=24" in script
    assert "market_states" in script
    assert "official_bet_count" in script
    assert '["azd", "auth", "token"' in script
    assert 'curl -sS -o "$tmp_dir/fetch' not in script
    assert 'predict_status" != "200" && "$predict_status" != "503"' in script
    assert 'health.get("expected_cells_per_game") != 15' in script


def test_bicep_disables_board_timer() -> None:
    bicep = Path("infra/resources.bicep").read_text(encoding="utf-8")
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'false'" in bicep
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'true'" not in bicep
