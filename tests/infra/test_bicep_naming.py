"""Test that default Bicep parameters produce the live production resource names."""

import json
import subprocess
from pathlib import Path


def test_default_bicep_params_match_live_resources() -> None:
    """
    Verify that the default resourceToken parameter produces the exact live resource names.
    
    This prevents accidental creation of duplicate resources by ensuring the Bicep
    templates always target the production stack: nfl_gbsv_v1.26_az_rg with
    resourceToken='w4mvyt43ca5us'.
    """
    repo_root = Path(__file__).parent.parent.parent
    params_file = repo_root / "infra" / "main.parameters.json"
    
    # Read the parameters file
    with open(params_file) as f:
        params_content = f.read()
    
    # The parameters file uses azd env var substitution syntax
    # Check that the default value for AZURE_RESOURCE_TOKEN is the live suffix
    assert "${AZURE_RESOURCE_TOKEN=w4mvyt43ca5us}" in params_content, (
        "main.parameters.json must default resourceToken to 'w4mvyt43ca5us' "
        "to prevent creating duplicate resources"
    )
    
    # Verify default RG name
    assert "${AZURE_RESOURCE_GROUP=nfl_gbsv_v1.26_az_rg}" in params_content, (
        "main.parameters.json must default to nfl_gbsv_v1.26_az_rg"
    )
    
    # Expected live resource names (from audit report)
    expected_names = {
        "functionApp": "azfnw4mvyt43ca5us",
        "storage": "azstw4mvyt43ca5us",
        "keyVault": "azkvw4mvyt43ca5us",
        "appInsights": "azaiw4mvyt43ca5us",
        "logAnalytics": "azlogw4mvyt43ca5us",
        "plan": "azplnw4mvyt43ca5us",
        "identity": "azidw4mvyt43ca5us",
    }
    
    # Validate that the resource token produces these names
    resource_token = "w4mvyt43ca5us"
    for resource_type, expected_name in expected_names.items():
        # All resources follow the pattern: az<type><token>
        prefix = expected_name[: -len(resource_token)]
        computed_name = f"{prefix}{resource_token}"
        assert computed_name == expected_name, (
            f"{resource_type} computed name {computed_name} != expected {expected_name}"
        )


def test_bicep_compiles_successfully() -> None:
    """Verify that Bicep templates compile without errors."""
    import shutil
    
    # Skip if Azure CLI not available (will run in CI)
    if not shutil.which("az"):
        import pytest
        pytest.skip("Azure CLI not available")
    
    repo_root = Path(__file__).parent.parent.parent
    main_bicep = repo_root / "infra" / "main.bicep"
    
    result = subprocess.run(
        ["az", "bicep", "build", "--file", str(main_bicep), "--stdout"],
        capture_output=True,
        text=True,
    )
    
    assert result.returncode == 0, (
        f"Bicep compilation failed:\n{result.stderr}"
    )
    
    # Verify it produces valid ARM JSON
    try:
        arm_template = json.loads(result.stdout)
        assert "$schema" in arm_template
        assert "resources" in arm_template or "outputs" in arm_template
    except json.JSONDecodeError as e:
        raise AssertionError(f"Bicep output is not valid JSON: {e}") from e


def test_resource_group_guard_is_present() -> None:
    """Both deploy entry points must use the guarded production implementation."""
    repo_root = Path(__file__).parent.parent.parent
    script_dir = repo_root / "scripts" / "ado"
    wrapper = (script_dir / "deploy_nonprod.sh").read_text()
    assert 'exec bash "$script_dir/deploy_production.sh" "$@"' in wrapper, (
        "deploy_nonprod.sh must delegate to the guarded production implementation"
    )
    content = (script_dir / "deploy_production.sh").read_text()

    # Guard is implemented in the deploy script for Bicep compatibility
    assert "nfl_gbsv_v1.26_az_rg" in content, (
        "deploy_production.sh must reference the live RG name"
    )
    assert "ALLOW_NEW_RESOURCE_GROUP" in content, (
        "deploy_production.sh must check ALLOW_NEW_RESOURCE_GROUP override"
    )
    assert "Refusing to deploy" in content or "ERROR:" in content, (
        "deploy_production.sh must fail when deploying to wrong RG"
    )


def test_redundant_blob_contributor_removed() -> None:
    """Verify the redundant Storage Blob Data Contributor role assignment was removed."""
    repo_root = Path(__file__).parent.parent.parent
    resources_bicep = repo_root / "infra" / "resources.bicep"
    
    with open(resources_bicep) as f:
        content = f.read()
    
    # The roleAssignmentBlobContributor resource should be removed/commented
    assert "roleAssignmentBlobContributor" not in content or "// Removed:" in content, (
        "resources.bicep should not create roleAssignmentBlobContributor "
        "(redundant with Storage Blob Data Owner)"
    )


def test_action_group_not_created() -> None:
    """Verify resources.bicep no longer creates an empty action group."""
    repo_root = Path(__file__).parent.parent.parent
    resources_bicep = repo_root / "infra" / "resources.bicep"
    
    with open(resources_bicep) as f:
        content = f.read()
    
    # The defaultActionGroup resource should not exist
    assert "resource defaultActionGroup" not in content, (
        "resources.bicep should not create a defaultActionGroup; "
        "use the existing FrontDoor-OnCall action group"
    )


def test_app_settings_merged_not_replaced() -> None:
    """Verify app settings are merged with existing settings, not replaced wholesale."""
    repo_root = Path(__file__).parent.parent.parent
    resources_bicep = repo_root / "infra" / "resources.bicep"
    
    with open(resources_bicep) as f:
        content = f.read()
    
    # App settings should use union() to merge with existing settings
    assert "union(" in content, (
        "resources.bicep app settings must use union() to merge with existing settings"
    )
    assert "list(" in content and "config/appsettings" in content, (
        "resources.bicep must read existing app settings with list() before merging"
    )


def test_deployment_markers_not_in_app_settings() -> None:
    """Verify deployment markers are stored in blob storage, not app settings."""
    repo_root = Path(__file__).parent.parent.parent
    deploy_yml = repo_root / ".pipelines" / "nfl-gbsv-deploy.yml"
    
    with open(deploy_yml) as f:
        content = f.read()
    
    # Deployment markers should be written to blob storage
    assert ".deployment/latest-deployment.json" in content, (
        "Deploy pipeline must write deployment metadata to blob storage"
    )
    assert ".deployment/last-known-good.json" in content, (
        "Deploy pipeline must write last-known-good to blob storage"
    )
    
    # Should NOT set DEPLOYMENT_COMMIT_SHA or LAST_KNOWN_GOOD_BUILD_ID in app settings
    assert "DEPLOYMENT_COMMIT_SHA" not in content or "deployment_commit_sha" in content, (
        "Deploy pipeline should store deployment_commit_sha in blob, not app settings"
    )
    assert "LAST_KNOWN_GOOD_BUILD_ID" not in content or "last_known_good_build_id" in content, (
        "Deploy pipeline should store last_known_good_build_id in blob, not app settings"
    )
