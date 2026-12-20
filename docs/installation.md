# Installation

Use a private working directory. Blindspot runs on the CPU, including numerical fitting and reporting. A GPU is optional for encoding public research inputs. Python 3.11 or later is required. The reference experiments used CPython 3.12.14 on macOS arm64. Platform-specific results are listed in [the audit](final-audit.md). Release archives are local and unpublished.

## From source

In the full checkout or unpacked source tree, create a fresh environment. Use the path to your interpreter if `python3.12` has a different name.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[app]"
python -m pip check
blindspot --help
```

On Windows PowerShell, the equivalent environment commands are `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Shell syntax is provided for convenience. The full research environment was tested on Apple Silicon. With uv, use `uv venv --python 3.12 .venv`, activate it and run `uv pip install ".[app]"`. An environment created without pip can use `uv pip check`.

To work on the package use `python -m pip install -e ".[app,dev]"`. Node is only needed to rebuild the dashboard or run its source checks. The wheel contains the production UI. Restart a running app after changing Python or rebuilding UI assets.

## From the local wheel

From a directory containing `dist`, run the following in an activated environment. The quoted extra selects the dashboard dependencies. Use the bare wheel path for a minimal numeric environment.

```sh
python -m pip install "dist/blindspot_audit-0.1.0-py3-none-any.whl[app]"
python -c "from importlib.metadata import version; print(version('blindspot-audit'))"
blindspot dashboard --demo
```

The version command should print `0.1.0`. Open [the loopback dashboard](http://127.0.0.1:8765). The service stops with Ctrl+C. For a no-server example, follow the [quickstart](quickstart.md).

The distribution is named `blindspot-audit`. It exports the `blindspot` package and command. Use the local wheel or source path to avoid a similarly named public project. Standard installation may fetch dependencies from a package index. To install offline, first download a complete wheelhouse on a machine matching the target interpreter and platform using `python -m pip download --only-binary=:all: -d wheelhouse "dist/blindspot_audit-0.1.0-py3-none-any.whl[app]"`. Transfer the wheelhouse through an approved channel, then run `python -m pip install --no-index --find-links=wheelhouse "blindspot-audit[app]==0.1.0"`.

## Extras

|Extra|Adds|Use|
|---|---|---|
|none|NumPy, SciPy, PyYAML|Predictions, callbacks, discovery, refits, CLI, offline reports|
|`app`|FastAPI, Pydantic, multipart parser, Uvicorn|Loopback API and dashboard|
|`torch`|PyTorch, torchvision, Pillow|Trusted live modules, image encoding|
|`text`|Transformers, Sentence Transformers, safetensors|Text pipelines and CLIP loading. Combine with `torch` for the reproduction pipeline|
|`bench`|scikit-learn, Matplotlib, psutil, threadpoolctl|Reference comparisons, figures and profiles|
|`dev`|pytest, coverage, httpx, static and build tools|Combine with `app` for local API tests|
|`notebooks`|nbclient, nbformat, ipykernel|Execute the examples without a notebook server|
|`qa`|Playwright, pip-audit|Browser and dependency checks|
|`paper`|Markdown renderer, Playwright, PyMuPDF|Build and proof the paper|

For the recorded M5 environment use `python -m pip install -c requirements/reference-macos-py312.txt -e ".[app,torch,text,bench,dev,notebooks,qa,paper]"` with the same interpreter and OS family. The [constraints](../requirements/reference-macos-py312.txt) record resolved versions. They do not include platform wheels, artifact hashes or accelerator drivers. Other platforms should resolve compatible dependencies from [pyproject.toml](../pyproject.toml). Record changes before comparing timings or exact outputs.

For browser tests or the report run `python -m playwright install --only-shell chromium` once. For full experimental work read the [dataset terms](../THIRD_PARTY.md) and [reproduction guide](benchmarks.md) first. Ordinary audit, queue and report commands make no model or data downloads.
