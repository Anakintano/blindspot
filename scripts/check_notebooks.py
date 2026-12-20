"""Run the repository's trusted example notebooks with this Python interpreter."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient
from traitlets.config import Config

ROOT = Path(__file__).resolve().parents[1]
NAME = "blindspot-examples"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh stored example outputs")
    args = parser.parse_args()
    paths = sorted((ROOT / "examples").glob("*.ipynb"))
    if len(paths) < 2:
        raise RuntimeError("expected at least two example notebooks")
    with TemporaryDirectory(dir="/tmp" if os.name == "posix" else None) as folder:
        config = Config()
        if os.name == "posix":
            # Keep the kernel sockets inside our private short-lived directory.
            config.KernelManager.transport = "ipc"
            config.KernelManager.ip = str(Path(folder) / "kernel")
        spec = Path(folder) / "kernels" / NAME
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Blindspot examples",
                    "language": "python",
                }
            )
        )
        os.environ.update(JUPYTER_PATH=folder, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
        for path in paths:
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
            # Use a blank kernel for every notebook and only retain portable metadata.
            meta = nb.metadata.kernelspec.copy()
            NotebookClient(
                nb,
                config=config,
                kernel_name=NAME,
                timeout=90,
                record_timing=False,
                resources={"metadata": {"path": str(ROOT)}},
            ).execute()
            nb.metadata = {"kernelspec": meta}
            nbformat.validate(nb)
            code = [c for c in nb.cells if c.cell_type == "code"]
            if not code or any(c.execution_count is None for c in code):
                raise RuntimeError(f"missing executed cells in {path.name}")
            if args.write:
                rendered = nbformat.writes(nb)
                if str(Path.home()) in rendered or str(ROOT) in rendered:
                    raise ValueError("local paths in outputs")
                path.write_text(rendered + "\n", encoding="utf-8")
            print(f"{path.name} · {len(code)} code cells passed")


if __name__ == "__main__":
    main()
