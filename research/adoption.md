# Adoption study and launch proposal

**Status** — Desk research and a proposed user study. No outreach, partnership, customer interview, telemetry, sales, payment, repository publication or hosted deployment has taken place. The software, measured examples and demonstrations are real. The adoption and business hypotheses below have not been tested with users.

## Positioning to test

A team already has an evaluation set, a classifier and a spreadsheet of mistakes. Its next question is which patterns repeat often enough to warrant a label budget. Blindspot gives it a local audit, every tested candidate with uncertainty, a list of examples to inspect and an explicit comparison of what changed after a refit.

Lead with that decision and the ability to keep examples on the researcher's machine. Avoid promises about automated root causes, universal fairness or annotation savings. The [comparison matrix](comparison.md) gives the overlapping capabilities of existing tools. A reason to trial this package alongside an existing viewer is the explicit separation of discovery, confirmation, label selection and evaluation.

## Potential first collaborators

The public pages below identify relevant research or integration surfaces. No interest or endorsement is implied.

|Group|Why this workflow might fit|Smallest useful test|
|---|---|---|
|UT Austin students and researchers in active learning|The [Machine Learning Laboratory](https://ml.utexas.edu/research) lists active learning and computer vision research. A local notebook and archived splits make a classroom replication possible.|Ask a volunteer to reconstruct the paired difference, then identify an evaluation weakness before writing any new method.|
|UT Austin vision researchers|The [Computer Vision group](https://www.cs.utexas.edu/~ai-lab/?cv=) describes recognition, retrieval and image organization. [RobIn Lab](https://robin-lab.cs.utexas.edu/) includes representation learning and perception.|Try independent classification examples split by scene or collection session. Ask whether the embedding neighborhood makes inspection faster. Restrict any pilot to offline classification.|
|Shift and robustness researchers|The [WILDS project](https://wilds.stanford.edu/) organizes realistic evaluation under shift. The [Waterbirds loader](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/waterbirds_dataset.py) documents a controlled auxiliary benchmark and its terms.|Replay the existing protocol and challenge the assumption that audit labels are already available. Compare against spending them directly on training.|
|Open-source model developers|The [PyTorch Forums](https://discuss.pytorch.org/) have projects, vision and NLP categories. The [Hugging Face Datasets API](https://huggingface.co/docs/datasets/package_reference/main_classes) exposes datasets and transformations.|Once authorized and in line with community rules, share a small local hook example with a specific question about batch extraction and stable IDs.|
|Small vision teams in manufacturing or catalog quality|A classifier may be evaluated under several cameras, sites or capture conditions. Human review time can dominate the cost of examining images.|Run a local historical audit with an unseen camera or time window held out. Measure review time and whether the queue changes a documented decision.|
|Text classification teams|A domain accuracy average can hide rare intents. Sensitive language often cannot leave the environment.|Start with de-identified embeddings and IDs. Compare a frozen candidate family with a class-stratified manual review. Keep source utterances local.|

## Demonstration tutorial

1. In a private project folder install `.[app]` and run `blindspot dashboard --demo`. Select **Axis detector**. Ask the viewer to predict the number of failures concealed by 92.25% confirmation accuracy.
2. Filter **Failure slices** to confirmed rows. Show the 62 errors among 137 backlit examples and the 663 complementary examples with no errors. Open a failure and a correct case. Distinguish the statistical test from the metadata description.
3. In **Active learning** rank 16 examples. Compare the ordered IDs with the entropy order in another export. Explain that human labels have not yet been obtained.
4. Compare the two synthetic models on identical IDs, then open the Waterbirds replay notebook. Have the viewer recompute the comparison against both random sampling and entropy.
5. Offer [the import recipe](../docs/formats.md) and ask the participant to run a small authorized dataset on their own machine, without sending inputs or exports. Stop the demo server.

## Case studies suitable for discussion

**A known sensor fault.** The generated stripe classifier misses 62 of 800 independent confirmation frames. All 62 mistakes lie in one confirmed region. A changed measurement window reduces the count to five on those same frames. That simple controlled example is useful for teaching interpretation. It says nothing about the accuracy of a production camera.

**A limited labeling budget.** In the Waterbirds [paired results](../results/waterbirds/acquisition/summary.json), 128 failure-aware queries improved the mean minimum group accuracy by 12.63 percentage points relative to random. The interval against entropy includes zero. Training on all audit examples plus random queries achieved a higher minimum, with a different sample mixture and no independent audit. A team should decide how much the diagnostic artifact itself is worth.

**An intent audit with a negative result.** The CLINC150 study found association between partition and intent even within supervised domains. The [worst-intent comparison](../results/clinc150/acquisition/summary.json) did not establish a benefit from failure-aware queries. Small intent groups and the choice of endpoint matter. A team that needs case review may value this result differently from one that needs model improvement.

## Proposed sequence after release authorization

|Phase|Activity|Evidence to collect before continuing|
|---|---|---|
|Private replication|Have a researcher unfamiliar with the code follow the wheel quickstart and replay the notebook on a clean environment. Obtain prior consent and use the synthetic data.|Record whether the first report and queue are produced without developer intervention. Track the first failure and time spent.|
|Source release|Confirm the project name and package namespace, review data rights, make a security contact available and publish only the approved files. Use the short tutorial, report and release notes.|Ask early users to identify the comparison population, correction family and most important caveat. A wrong interpretation is a usability issue.|
|Small pilots|Try a vision and a text classification workflow with partners who retain their own data. Freeze a question and alternative before examining outcomes.|Measure repeat use on a new model version, review time, percentage of items judged actionable and what the team changed. Include abandoned pilots in the denominator.|
|Integration decision|Build the smallest export or importer repeatedly requested by independent teams.|Demonstrate an end-to-end round trip with stable IDs and a measurable reduction in manual steps. Stop if a documented snippet already solves the problem.|

Do not use stars or downloads as a substitute for successful adoption. Report installation success as successful clean installs divided by attempted installs. Report activation as participants completing a first independent audit divided by starters. Report repeated use only among people observed long enough to repeat. Attribute time savings only to a matched task with the same starting data and success criterion.

## Feedback, with no automatic telemetry

Provide an opt-in local worksheet. Ask for version, OS family, task, rough row and class counts, split unit, time to a report, command or view that broke, whether a conclusion changed, and what the participant would do without the tool. Ask the participant to classify the most helpful finding as a model issue, data issue, known limitation, inconclusive observation or false alarm. Record time spent verifying it. Use the [issue forms](../.github/ISSUE_TEMPLATE) only for redacted, reproducible reports after public release.

Do not request images, original text, labels, predictions, embeddings, names, private paths, screenshots of real runs or serialized audits. Agree on purpose, visibility, retention and deletion before any voluntary study. Let participants decline recording and retract notes. Separate a participant's report from independently measured outcomes. Summarize blockers by severity and frequency. Translate reproducible issues into regression tests and record the release that resolved them.

## Candidate integrations

- **FiftyOne.** Map query IDs and adjusted decisions back to original samples and expose a [dataset view](https://docs.voxel51.com/user_guide/using_views.html). Verify one-to-one joins and distinguish immutable source IDs from display labels.
- **CVAT.** Build a local manifest for selected inputs, convert only through a [supported task format](https://docs.cvat.ai/docs/dataset_management/formats/) and reconcile review output to queried IDs. The Blindspot CSV alone is not a CVAT task.
- **Hugging Face Datasets.** Prototype a column mapping for split, ID and representation. Include tests for ID preservation after filtering and shuffling. The existing text pipeline adapter handles inference only.
- **MLflow.** Test writing aggregate metrics and an explicitly redacted summary into a [local tracking store](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/). Require explicit approval before enabling any external tracking destination.

These are candidate partnerships or extensions. None is advertised as an existing supported connector.

## Optional commercial path

Keep local numerical algorithms, file import, dashboard, exports, validation and refits usable without an account, subscription or network. If teams repeatedly ask for private deployment support, first test paid installation, training and reproducibility assistance as a service. A customer can retain every artifact locally.

Only after documented demand consider shared access control, review assignments, scheduled evaluations, cross-run retention and larger compute workers. A separate managed offering would need isolation, deletion and export guarantees, data-use agreements, operational security review and a plan for incident response. A local runner returning approved aggregates might fit better than hosting raw inputs. Avoid using restricted research datasets as commercial demonstration assets.

Validate willingness to pay against the time teams actually spend on repeated evaluations. Compare deployment and support hours, compute and storage against an explicit budget from prospective users. Seek concrete pilot commitments, record refusals and discontinue the commercial path if repeat use or a sustainable cost structure is absent. No market-size, revenue, customer or conversion claims are supported by this desk study.
