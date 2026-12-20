# Local execution plan

1. Inspect the machine and pin a repeatable environment. Review literature and tools, write down evaluation choices before measuring test performance.
2. Establish contracts and reference tests, then build the numerical core. Lock partitioning, model selection, validation family and budgets.
3. Run Waterbirds first if a documented public distribution is accessible. Use controlled CIFAR-10 shifts as the fallback. Check source identities and exact duplicates. Cache frozen representations locally. Keep raw data out of version control.
4. Fit and audit the base model. Compare label acquisition with equal initial data and budgets. Retain per-seed, per-group evidence even for negative outcomes.
5. Expose the same implementation through a Python package, local CLI, offline report, FastAPI and a React interface. Test actual integrations.
6. Profile before optimizing. Run predefined ablations and independent image/text extensions as resources permit.
7. Generate the paper, learning guide, notebooks, release and portfolio materials. Independently check claims and install the wheel in a fresh environment.

Target one heavy process at a time, up to four CPU threads during linear algebra, inference batches of 32–64 on MPS or CPU, under 8 GiB process memory and 15 GiB new disk usage. Reduce batch size on pressure. Prefer one deterministic feature pass per encoder and small convex heads across many seeds. Allow up to 3 hours for data acquisition and encoding, 6 for experiments and diagnostics, and 12 for implementation, documentation and verification, leaving 3 hours for recovery. No network at audit time. Use only public unauthenticated downloads to prepare benchmark inputs and tools. Track process peak memory separately from device allocation. Keep a runnable Git checkpoint after each stage.
