# Contributing to Blindspot

Contributions should make an audit more accurate, interpretable, repeatable or usable. Small reproductions, negative results and corrected derivations are valuable. The public repository includes source code and aggregate results.

## Development environment

Use CPython 3.12 and Node 24 for the reference toolchain. From a full source checkout:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[app,dev,bench,notebooks,qa]"
npm ci --prefix frontend --ignore-scripts
python -m playwright install --only-shell chromium
```

Add `torch,text` to exercise the optional frameworks and `paper` to rebuild the PDF. For uv instructions and recorded dependency constraints see [installation](docs/installation.md). Keep `.venv`, `.blindspot`, `.local`, private inputs and generated reports out of commits.

## Make and check a change

1. Reproduce the issue with a tiny synthetic example. Before changing an estimator, write down the mathematical invariant and a counterexample the current version mishandles.
2. Add a failing test in [tests](tests) or the [frontend tests](frontend/src). Prefer analytical or independent numerical references. Assert the scientific property, including confidence, support or data separation when relevant.
3. Keep public signatures documented. Persist stable identifiers and raw choices. Provide migration notes or a compatibility path for changes to CLI flags, JSON, archive keys or class ordering.
4. Run the relevant checks below. Verify installation from the built wheel for import, distribution and user-interface changes.
5. Describe the actual evidence, numerical environment and residual risks. Review staged files for personal paths, model binaries, copyrighted data and user content.

```sh
python -m pytest -q --cov=blindspot --cov-report=term-missing
ruff check src tests examples benchmarks scripts
ruff format --check src tests examples benchmarks scripts
mypy src/blindspot
python -m scripts.check_docs --walkthroughs
```

For the dashboard, run the following from the repository root.

```sh
cd frontend
npx --no-install prettier --check src index.html
npm run typecheck
npm run lint
npm test
npm run build
cd ..
python -m scripts.dashboard_qa --output .local/qa
python -m scripts.check_explorer
```

Commit updated built assets alongside source changes. Inspect the light, dark, mobile, empty and error states. Test keyboard access, focus restoration, text alternatives and long labels. The browser harness uses a temporary private store and a short-lived loopback port. Pass `--waterbirds` only with a prepared research cache. No raw dataset is needed for the default checks.

## Scientific changes

Keep the original [protocol](research/protocol.md), [configuration files](experiments) and [reference records](results/README.md) intact when proposing new analyses. Create a new experiment ID and document what was decided before reviewing outcomes. Name the sample unit, independent splits, allowed labels, total cost, model-selection rule, baseline, budget, metric, multiplicity family and stopping criteria. Report every seed and convergence warning. Do not silently exclude failures, change the primary budget or tune on final labels.

Use the same training data, feature convention, label budgets and evaluation splits for compared interventions. Confirm the ranking function has no pool labels, protected attributes or evaluation groups. Record code, hardware, versions and output digests. Performance changes need an output-equivalence test, matched inputs, repeated timings and memory measurements. Put exploratory results in a separate path and distinguish them from the primary study.

## Issue and review process

Participation is governed by the [code of conduct](CODE_OF_CONDUCT.md). Use the [bug](.github/ISSUE_TEMPLATE/bug.yml), [research](.github/ISSUE_TEMPLATE/research.yml) and [workflow](.github/ISSUE_TEMPLATE/feature.yml) templates with de-identified, synthetic examples. Keep sensitive issues private and follow [security guidance](SECURITY.md).

To submit a pull request, fork the repository, branch from `main`, and open an issue (or comment on an existing one) before starting larger changes. Fill out the [pull request template](.github/pull_request_template.md) with the commands run and observed outcomes. Note that first-time contributor fork workflows in [the CI workflow](.github/workflows/ci.yml) await maintainer approval before running, and any change in [frontend](frontend) requires rebuilding and committing [the bundled UI](src/blindspot/ui) (`npm run build`) so the `dashboard` check stays clean. Follow the [release checklist](docs/release.md) before proposing a distributable build. Please disclose material automated assistance, credit upstream work, and submit only contributions you have the right to license.
