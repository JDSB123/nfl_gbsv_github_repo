from pathlib import Path


def test_verify_script_falls_back_when_arm_hostname_is_empty() -> None:
    script = Path("scripts/ado/verify_postdeploy.sh").read_text(encoding="utf-8")
    assert "properties.defaultHostName" in script
    assert "azurewebsites.net" in script
    assert "AZURE_FUNCTION_NAME" in script
    assert "Unable to resolve default hostname" in script
    assert "AZURE_FUNCTION_ROUTE_PREFIX" in script
    assert "/api/health" in script
    assert "/api/scope" in script
    assert "/api/predictions" in script
    assert "/api/nfl" in script
    assert "production_fetch=/fetch/nfl" in script
    assert "staking_policy" in script
    assert '["azd", "auth", "token"' in script
    assert 'curl -sS -o "$tmp_dir/fetch' not in script
    assert 'curl -sS -o "$tmp_dir/api_nfl.json" -w "%{http_code}" "$nfl_api_url"' in script
    assert 'predictions_status" != "200"' in script
    assert 'nfl_api_status" != "200"' in script
    assert 'health.get("expected_cells_per_game") != 15' in script


def test_bicep_disables_board_timer() -> None:
    bicep = Path("infra/resources.bicep").read_text(encoding="utf-8")
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'false'" in bicep
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'true'" not in bicep
