# Release ZIP permission correction — 2026-10-19

## Observed production blocker

[Production build 4889](https://dev.azure.com/greenbiercapital/gbsv-dashboard/_build/results?buildId=4889)
validated and deployed main revision `563a1cb8c88b986fb9feb414d5e3f961d1f50d80`.
The authenticated live health response then reported `status=alive` and
`release={"status":"INVALID","reason":"PermissionError"}`. The release-board
refresh correctly waited for verified worker identity and never sent the rebuild
POST. Its log 39 repeatedly recorded that the worker had no verified bundled
release provenance. The run was explicitly canceled at 22:20:10 UTC while this
packaging correction was prepared; the final deployment gate did not pass.

## Cause and correction

The package builder used `ZipFile.write` for source files and
`ZipFile.writestr(name, contents)` for the generated release manifest. The latter
creates an entry with Unix mode `0600`. After extraction under a different owner,
the Functions worker cannot read that manifest. The local original probe had 141
readable source entries and one owner-only manifest. Repeating the prior builder
against the final main runtime tree produced 149 entries: 148 with mode `0644` and
the manifest with mode `0600`. Actual extraction with `unzip` retained those modes,
consistent with the observed live `PermissionError`.

`scripts/ado/package_release.py` now writes every runtime member, including the
manifest, with explicit Unix regular-file mode `0644`. This also handles source
files created under a restrictive build umask. Package verification rejects any
entry that lacks those regular-file permissions before deployment. The manifest,
revision, source-file hashes, dependency hashes, and live freshness checks remain
fully enforced.

## Focused proof

The corrected full package has 149 entries, all `0644`. After actual `unzip`
extraction, the manifest is readable by a worker that is not the extracting owner;
no extracted file lacks the other-read bit. The sandbox disallows switching the
local subprocess UID/GID, so this evidence examines actual extracted permissions
and does not claim that an unprivileged worker was executed locally.

Three new regression cases cover a restrictive source-file mode and rejection of
an owner-only manifest or application file even when their content hashes remain
valid. The existing tampering test retains archive attributes so it continues to
test content-integrity rejection independently.

```text
PYTHONPATH=src .venv/bin/python -m pytest tests/unit/test_release_corrections.py -q --no-cov
55 passed in 13.04s

.venv/bin/python -m ruff check scripts/ado/package_release.py tests/unit/test_release_corrections.py
All checks passed!
```

The fixed verifier rejects the prior-permission package. Rebuilding the same main
runtime tree with the corrected builder preserves all content digests:

| Runtime input | SHA-256 |
| --- | --- |
| Source tree | `4af26dbdab4b54ce3227f9f0af7f251192c1a0128d46979df5823a031d621486` |
| Frozen requirements | `f0a3efec3ffc435bdbd2e8c43dcd9d6c9e6f83a7b015f1587818fbdc8c9aedda` |
| Lock file | `1debe9610ba47c3902ce55354eb337a3701d865b276ef485c2d3b391935e1745` |

The local package uses the main base revision solely for this controlled
comparison. CI will stamp the hotfix build's actual revision in its release
manifest. Required PR validation, normal production deployment, a durable
zero-capture board rebuild, and final worker/board release and freshness checks
must still succeed before reporting live completion.

Machine-readable evidence is recorded in
`release_zip_permission_validation_2026-10-19.json`. No credentials are included.
