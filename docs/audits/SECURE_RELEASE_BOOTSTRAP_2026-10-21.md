# Secure release bootstrap

UTC date: 2026-10-21 (2026-10-20 America/Chicago).
Base main revision: 2739f3f8dba732a4ab04f4f3b93fea2694a65211.
Scope: release tooling only; no model coefficients, betting gates, runtime
requirements, resource permissions, or infrastructure provisioning changes.

Main build 4939 already audited certifi 2026.10.19 with no known runtime
vulnerabilities. Its shared CI template still bootstrapped uv 0.11.24 using the
hosted interpreter's pip. A repaired application dependency does not repair
vendored certificate bundles in older pip/uv executables.

The shared release bootstrap now installs pip 26.2.2 from the exact wheel and
SHA-256 published by the Python security team. It uses --no-deps for this first
step, then installs certifi 2026.10.19 and uv 0.13.4 through the repaired pip.
TLS verification is not disabled. A failed bootstrap stops; an unreviewed uv
version is rejected before invoking Python. Existing locked-dependency,
coverage, vulnerability, package-provenance and production-branch gates remain.

Local evidence: bash syntax validation and six isolated command-contract tests
passed on Python 3.13.5. Those tests use a recording shell fixture and do not
download packages. Full locked-environment CI and deployment must be verified
from their actual Azure DevOps run; this document does not predeclare success.

The research score-path candidate is not merged or promoted by this change.
The current main model, including its newer segment-score implementation and
PASS/no-validated-skill controls, is preserved. Research branches are retained.

Commands:

```bash
bash -n scripts/ado/bootstrap_python_tools.sh
python -m pytest tests/unit/test_secure_bootstrap.py -q
```

Primary security source and externally verified pip wheel hash:
https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576
https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2

No GitHub repository or workflow is created; these are public upstream security
references. Azure DevOps remains the NFL source of truth.
