# Local release procedure

**0.1.0 is unpublished.** Nothing here creates an account, tag, remote, PyPI upload, deployment or public release. External publication is a separate decision. Do not use a real user workspace for release tests.

See the [verification record](final-audit.md) for the checks completed on the reference machine. This checklist is reusable for subsequent builds.

## Outputs

|Local artifact under `dist`|Use|
|---|---|
|`blindspot_audit-0.1.0-py3-none-any.whl`|Install just the Python package, CLI, benchmark modules, configuration files and bundled UI. Optional extras install separately|
|`blindspot_audit-0.1.0.tar.gz`|Buildable Python source distribution with original source, compiled dashboard, test modules and selected docs. Research outputs and frontend development sources live in the full checkout|
|`blindspot-0.1.0-source.zip`|Full tracked Git snapshot including frontend source, notebooks, report, configurations, compact arrays and figures. No private workspace or Git metadata|
|`blindspot-0.1.0-results-local.zip`|Optional local-only bundle containing all result records plus the 30 dense logit archives. Keep private pending data-rights review|
|`blindspot-0.1.0-history-local.bundle`|Optional local Git backup of the current branch and all its ancestors. It includes prior revisions and commit metadata. Keep private|
|`release.json` and `SHA256SUMS`|Git commit, file sizes and SHA-256 checksums of the current build|

Use the full checkout or source ZIP for linked research documents. Extract the optional results bundle into a **separate** directory and run `python scripts/verify_results.py --results /path/to/extracted/results --full` from the checkout to check the extra arrays. Recreate source inputs separately using [the study guide](benchmarks.md).

## Preflight checklist

- [ ] Review a clean Git diff, current decisions, [security policy](../SECURITY.md), [licenses](../THIRD_PARTY.md) and dependency notices. Check that no private archives, user paths, keys, input thumbnails or model binaries are tracked.
- [ ] Keep the command, API schema version, package metadata, dashboard package and changelog consistent. Review all new public names, schema changes and migration requirements.
- [ ] Follow [the contributor checks](../CONTRIBUTING.md), including a clean UI rebuild. Check no uncommitted differences in `src/blindspot/ui`. Run the research verifier and executed notebooks.
- [ ] Run `pip-audit -r requirements/reference-macos-py312.txt --no-deps --disable-pip` on the complete public pin list and `npm audit` in `frontend` and `scripts/paper`. Review omitted or newly resolved dependencies separately. A clean audit is a point-in-time check.
- [ ] Rebuild the report with `python scripts/build_report.py --proof --output .local/proof.pdf` and check claims against data. Keep publication figures from the intended original run. Preserve negative results and protocols.
- [ ] Walk the demo and the real-data dashboard, inspect accessibility and interaction test output, and confirm downloads and empty/error states.
- [ ] Check privacy and redistribution terms again if the intended audience changes.

## Build and inspect

Use the `dev` and `app` extras. The build command creates the sdist first and builds the wheel from that archive. Use a fresh `dist` directory or compare known versioned files explicitly. Do not remove unrelated work.

```sh
python -m build
python scripts/check_dist.py
python3.12 -m venv .venv-release
.venv-release/bin/python -m pip install dist/blindspot_audit-0.1.0-py3-none-any.whl
.venv-release/bin/python -I scripts/smoke_install.py
.venv-release/bin/python -m pip install 'dist/blindspot_audit-0.1.0-py3-none-any.whl[app]'
.venv-release/bin/python -m pip check
.venv-release/bin/python -I scripts/smoke_install.py --app
.venv-release/bin/python -m scripts.check_docs --walkthroughs
```

The inspector checks filenames, package source equality, license copies, metadata, entry points, wheel RECORD hashes and installed assets. Each smoke check uses an empty private working directory and isolated Python imports. The app test starts a short-lived loopback process and checks live static assets, the API, queue and report. The last command checks trusted examples from the full project tree using the installed package, its app extra and the system `curl` executable. It needs no browser. The [CI workflow](../.github/workflows/ci.yml) runs tests and build checks on pushes and pull requests if the repository owner later enables it. It has read-only repository permissions, no deployment step and no study downloads.

## Assemble a checkpoint

After committing the reviewed changes locally, run `python -m scripts.archive_release`. Add `--with-logits` only when the complete verified research outputs are present. The assembler checks that the working tree is clean, records the commit and packages only the reviewed tree. It validates the extra dense arrays against the study digests when requested. It does not tag the repository. From `dist` verify with `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux. Checksums identify accidental changes and are not a signature or a proof of origin.

## Test a complete local handoff

Use the following commands on the original clean branch with the verified features, dense outputs and built distributions present. The optional `--with-history` flag records the branch and its commit count. Untracked files, other branches, environment settings and the private dashboard registry are excluded.

```sh
python -m scripts.archive_release --with-logits --with-history
(cd dist && shasum -a 256 -c SHA256SUMS)
.venv-release/bin/python -m scripts.check_handoff --cache .local/data
```

The last command checks the manifest against the current Git commit, restores the ZIPs into temporary directories and matches each file to the working copy. It runs the offline study verifier from the extracted source, checks the full results against the cache and recomputes training gradients. It also restores the optional history, checks the branch and commit and runs `git fsck --strict --full`. This command is for the maintainer's own trusted artifacts. Omit `--cache` for a compact build, or to skip the additional feature-based checks.

To recover a working checkout with its history from your trusted backup, run `git clone dist/blindspot-0.1.0-history-local.bundle blindspot-restored` from the project root. This creates a new directory with a local bundle as its origin. Install from that directory using [installation](installation.md). Recover the complete research results separately following the directions above. The [source ZIP](#outputs) also works without Git history.

## Version strategy and eventual external release

Use major.minor.patch versions. During 0.x, incompatible public changes require a minor version bump and migration notes. Reserve patches for compatible fixes. From 1.0, increment major for incompatible API or persistent data changes, minor for compatible features and patch for fixes. Version audit schemas separately. Preserve immutable scientific artifacts and mark any corrected analysis as a new revision.

Before any public launch, secure explicit owner authorization, verify repository and distribution names, review the right to share each dataset-derived artifact, add accurate external links, establish a private security channel, run hosted CI on the intended targets and review the final manifest. Do not publish private results, third-party input caches or demo registries. Record provenance and follow [the adoption proposal](../research/adoption.md) only after approval.
