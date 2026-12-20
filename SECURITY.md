# Security and privacy

Blindspot 0.1 is intended for one trusted user on a private computer. The core and app perform local inference, analysis, storage and rendering. The design assumes control of the operating system account, environment, local files and model code. A hostile local user, a compromised model process or a publicly exposed API is outside this trust boundary.

## Before using sensitive data

- Have permission to process the examples, predictions, labels and metadata. Minimize and pseudonymize identifiers. Remove text, images and sensitive attributes you do not need. Embeddings, inferred attributes, scores and group assignments can also reveal information.
- Use a private working directory, private temporary storage and a restrictive file-creation mask where available. Keep exports and caches outside shared folders and source control. The store uses a private directory by default and restrictive database permissions on POSIX, with no application-level encryption. Existing folder permissions, backups and synced drives are under your control.
- The service binds to `127.0.0.1`. Do not expose it with port forwarding, tunnels, public listeners, proxies or shared notebook services. The same-origin policy checks Host, Origin and fetch context. Writes need `X-Blindspot: 1` and a bounded request length. These checks reduce browser cross-origin risks. Other programs running on this computer can call the service. No login or user authorization layer is present.
- The browser uses local assets and content security rules. Remote preview URLs and arbitrary local paths are unsupported. Small inline PNG, JPEG or WebP previews may be displayed. Only supply media from sources you trust. Stop the server when finished.

## Files, models and computation

The web and CLI prediction import path accepts a bounded array archive and scalar metadata. It rejects executable object arrays, unrecognized archive members, path traversal, duplicate names, oversized inputs and inconsistent shapes. It checks headers before allocating arrays and uses `allow_pickle=False`. There is no model upload endpoint. YAML loading uses a safe loader with duplicate-key and alias checks. Run keys use an allowlist and inputs are verified by SHA-256 on replay. A digest detects a change relative to the stored reference. It does not authenticate a maliciously replaced workspace.

Only run reviewed adapter callbacks and model objects in a trusted environment. Do not pass arbitrary user-supplied files to unrestricted Python pickle, Torch or joblib loaders. Prefer numerical weights and reviewed model definitions. The benchmark fetches named public inputs only when preparing research data or explicitly running a device profile that needs them. It verifies pinned digests before use, requests restricted weights-only loading for the known ResNet state dictionary and uses local safetensors for the transformer weights. Hugging Face downloads are explicit public file requests. Never enable remote executable code to make an unknown model import work. Treat model code, notebook cells, checkpoint files and benchmarks as trusted local inputs.

Import caps are documented in [the schema](docs/formats.md#local-limits). They do not make arbitrary archives safe to accept from the Internet. Memory use, archive expansion, complex metadata, numerical work and rendered images may exceed available resources. Keep limits conservative and avoid concurrent heavy jobs. The SDK, internal checkpoint reader and research scripts expect trusted in-process inputs or verified study files. They are separate from the bounded import endpoint.

## Stored data and sharing

The run home contains private NPZ copies and a SQLite registry with settings, digests, summary and compressed JSON. It persists until you remove it. Job progress expires. JSON contains sample IDs, per-class probabilities, selected examples and metadata, including supplied input previews. HTML contains configuration, descriptions and selected IDs. CSV contains identifiers and scores and escapes common spreadsheet formula prefixes. Treat every export as sensitive. Prefer programmatic CSV readers with no formula evaluation. Review screenshots, logs and reports manually before sharing.

Use a private directory that other users cannot modify. The registry and output writers reject symbolic links at the destination file. CLI exports, SDK archives and head saves write a private temporary file alongside the destination and then replace it. This guards against partial file writes. It does not guard against hostile directory changes, power loss or a compromised user account.

There is no telemetry. Ordinary app use sends requests only to the same local service. Installing dependencies, running dependency audits and preparing public studies may contact external package or asset hosts. No training examples need to be submitted for those operations. If the data must remain on an isolated computer, use an approved offline wheelhouse. See [installation](docs/installation.md).

To retire a workspace, stop all writers, verify any required backups, and remove its private home, temporary directories and exported files according to your data policy. The application has no automatic erasure or secure-wipe guarantee. Keep the underlying project's research caches separate from your own inputs.

## Reporting an issue

This local candidate has no public security inbox. Before external launch designate a monitored private reporting channel and enable private vulnerability reports on the repository host. For local review, prepare a minimal synthetic reproduction, package version, OS, observed effect and affected interface. Share privately with the project maintainer using an approved channel. Keep real data, credentials, absolute private paths and potentially harmful details out of public issue templates. No current security certification or support SLA is claimed.

A confirmed error association cannot establish causation, safety, fairness or regulatory compliance. See [scientific limitations](docs/limitations.md).
