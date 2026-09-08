from pathlib import Path


def test_verify_script_falls_back_when_arm_hostname_is_empty() -> None:
    script = Path("scripts/ado/verify_postdeploy.sh").read_text(encoding="utf-8")
    assert "properties.defaultHostName" in script
    assert "azurewebsites.net" in script
    assert "AZURE_FUNCTION_NAME" in script
    assert "Unable to resolve default hostname" in script
    assert "/api/predictions" in script
    assert "staking_policy" in script
    assert "Do not invoke /fetch/nfl" in script
    assert 'curl -sS -o "$tmp_dir/fetch' not in script
