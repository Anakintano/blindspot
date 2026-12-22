# Open issues and constraints

## Current at M9

- The release supports single-label classification with frozen representations and linear head refits. It has no end-to-end encoder training, Group DRO training, distributed processing or automatic subject-level dependency correction.
- The Waterbirds result is conditional on the chosen corpus, encoder, labeling costs and repeated test set. The primary comparison against random passed. The incremental effect over entropy was inconclusive. Four aware and three standard mixture fits reached the original iteration cap. One aware confirmation changed under a longer cap. These runs remain in the results.
- Probability rounding and Wilson boundary handling are corrected in code. The original records and their 17 endpoint corrections remain traceable. Binomial draws can vary with NumPy versions. The committed count archive preserves the reference intervals. Different devices can still alter embeddings, rankings and fitted parameters.
- The app is single-user and local. The run store is unencrypted. Jobs do not survive process exit. Do not expose the server, registry or sensitive exports to other users. Input limits cannot bound peak allocation in every linear algebra backend.
- Tested on Apple Silicon macOS with Chromium and via GitHub Actions CI on Ubuntu Linux (Python 3.11, 3.12 and 3.14). Independent human review, Windows, CUDA and PyPI package publication have not taken place. Review [terms](THIRD_PARTY.md), [security](SECURITY.md) and [limitations](docs/limitations.md) before any change of audience.

## Earlier observations, including resolved issues

- M0. Stanford's direct Waterbirds URL did not connect during inspection. Check alternative public distributions. The composite images have separate source rights and will stay outside the repository.

- M1. Stanford download issue resolved via the version-pinned WILDS mirror. Dataset terms preclude including images in a public software release. Pretraining overlap cannot be excluded.

- M2. Synthetic data are easy by design. Numerical tests do not address unknown semantic meaning or unmodeled dependencies between real rows. EM may reach a local solution or iteration cap.

- M3. At the 100-iteration cap 4/10 aware fits and 3/10 standard mixtures had not reached tolerance. All objectives were nondecreasing. Preserve the primary and quantify sensitivity separately in M7.

- M4. Entropy outperforms failure at 512 on worst group. The class-balanced variant improves worst group but loses overall accuracy. Intervals cover randomization conditional on a fixed test set only. The audit needed 1,199 additional labeled examples.

- M5. Run records are local to the selected home. Full artifact hydration is intended for bounded datasets. The dashboard command and secondary dataset runners depend on the next milestones.

- M6. Automated single-browser checks are not a full accessibility or security certification. Loopback assumes a trusted computer. Jobs are transient, run artifacts persist. Browser transfer is bounded to interactive data sizes.

- M7. Original EM cap left 4/10 aware and 3/10 standard Waterbirds fits short of tolerance. Extended aware fits converged, one status changed. Secondary minimums on 30-row intent groups are noisy. No evidence of universal policy dominance. Class reweighting cost overall accuracy. All image inputs and full logits remain local. PDF, package smoke tests and final release review are next.

- M8. Clean wheel and editable installation checks passed. Remaining M9 checks include numerical edge cases, local import and export behavior, UI and research claims. CI has been prepared locally only. No Linux, Windows, hosted security review or published package claim. Reference data rights and labelling costs still constrain use.
