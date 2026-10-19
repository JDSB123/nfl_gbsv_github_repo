import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("arm_property", "expected_host"),
    [
        ("None", "test-only-nfl.azurewebsites.net"),
        ("nested.test-only.invalid", "nested.test-only.invalid"),
    ],
)
def test_verify_script_falls_back_when_arm_hostname_is_empty(
    tmp_path: Path, arm_property: str, expected_host: str
) -> None:
    """Exercise both ARM fallback branches through the helper the verifier sources."""
    scripts = Path(__file__).resolve().parents[2] / "scripts/ado"
    helper = scripts / "function_endpoint_context.sh"
    verifier = (scripts / "verify_postdeploy.sh").read_text(encoding="utf-8")
    assert 'source "$script_dir/function_endpoint_context.sh"' in verifier
    assert "load_function_endpoint_context" in verifier
    # The existing azd token fallback remains available when ARM host keys are absent.
    assert '["azd", "auth", "token"' in helper.read_text(encoding="utf-8")
    az = tmp_path / "az"
    az.write_text(
        '#!/usr/bin/env bash\ncase "$*" in\n'
        ' *"functionapp show"*"--query defaultHostName"*) echo None ;;\n'
        ' *"functionapp show"*"--query properties.defaultHostName"*) '
        'echo "$TEST_ONLY_ARM_HOST" ;;\n'
        ' *"functionapp keys list"*) echo TEST_ONLY_FUNCTION_KEY ;;\n'
        " *) exit 2 ;;\nesac\n",
        encoding="utf-8",
    )
    az.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail\nsource "$1"\nload_function_endpoint_context\n'
            'printf "%s\\n" "$default_host_name" "$route_base"\n',
            "test-endpoint-context",
            str(helper),
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "AZURE_RESOURCE_GROUP": "TEST_ONLY_NFL_GROUP",
            "AZURE_FUNCTION_NAME": "test-only-nfl",
            "AZURE_FUNCTION_ROUTE_PREFIX": "/test-prefix/",
            "TEST_ONLY_ARM_HOST": arm_property,
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [expected_host, "/test-prefix"]


def test_bicep_disables_board_timer() -> None:
    bicep = Path("infra/resources.bicep").read_text(encoding="utf-8")
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'false'" in bicep
    assert "GBSV_NFL_ENABLE_BOARD_TIMER: 'true'" not in bicep
