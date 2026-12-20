"""Small, validated YAML configuration for local runs."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from .core import DEFAULT_SLICES, SliceConfig, positive_int, valid_text
from .discovery import METHODS


def identifier(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is None:
        raise ValueError(
            "ID must start with a letter or digit and use 1–64 letters, digits, _ or -"
        )
    return value


@dataclass(frozen=True)
class Settings:
    model_name: str = "Classifier"
    dataset_name: str = "Evaluation"
    task: str = "image_classification"
    class_names: tuple[str, ...] | None = None
    seed: int = 17
    method: str = "aware"
    slices: SliceConfig = DEFAULT_SLICES

    def __post_init__(self) -> None:
        for name in [self.model_name, self.dataset_name]:
            if not valid_text(name) or len(name) > 160:
                raise ValueError("model and dataset names must contain 1–160 characters")
        if (
            self.task not in ("image_classification", "text_classification")
            or self.method not in METHODS
        ):
            raise ValueError("invalid task or discovery method")
        object.__setattr__(self, "seed", positive_int(self.seed, "seed", 0))
        if self.class_names is not None and (
            not isinstance(self.class_names, tuple)
            or any(not valid_text(s) or len(s) > 128 for s in self.class_names)
            or len(set(self.class_names)) != len(self.class_names)
        ):
            raise ValueError("class_names must contain unique nonempty strings")
        c = self.slices
        if not isinstance(c, SliceConfig):
            raise ValueError("slices must be a SliceConfig")
        if c.k > 64 or c.bootstrap > 100_000 or c.max_iter > 1000 or (c.dimensions or 0) > 512:
            raise ValueError("configuration exceeds local resource limits")

    @classmethod
    def parse(cls, obj: dict[str, Any]) -> Settings:
        if not isinstance(obj, dict) or set(obj) - {f.name for f in fields(cls)}:
            raise ValueError("unrecognized model settings")
        values = dict(obj)
        try:
            values["slices"] = SliceConfig(**values.get("slices", {}))
            if values.get("class_names") is not None:
                if not isinstance(values["class_names"], (list, tuple)):
                    raise ValueError("class_names must be a list")
                values["class_names"] = tuple(values["class_names"])
            return cls(**values)
        except (TypeError, OverflowError) as exc:
            raise ValueError("invalid slice parameters") from exc

    def auditor_options(self) -> dict[str, Any]:
        options = asdict(self)
        del options["slices"]
        return {**options, "config": self.slices}


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise ValueError("expected a settings mapping")
        keys = [key.value for key, _ in node.value]
        if any(not isinstance(k, str) for k in keys) or len(keys) != len(set(keys)):
            raise ValueError("invalid or duplicate configuration key")
        return super().construct_mapping(node, deep)


def read_config(path: Path) -> tuple[str, str, Path, Settings]:
    """Resolve only a data file contained in the configuration directory."""
    if not path.is_file():
        raise ValueError("configuration must be a regular file")
    if path.stat().st_size > 64 * 1024:
        raise ValueError("configuration exceeds 64 KiB")
    text = path.read_text(encoding="utf-8")
    try:
        if any(
            isinstance(t, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
            for t in yaml.scan(text)
        ):
            raise ValueError("YAML aliases and anchors are not supported")
        settings = yaml.load(text, Loader=_ConfigLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("invalid YAML configuration") from exc
    if not isinstance(settings, dict) or not isinstance(settings.get("data"), str):
        raise ValueError("provide a data path")
    relative = Path(settings.pop("data"))
    base = path.resolve().parent
    data = (base / relative).resolve()
    if relative.is_absolute() or not data.is_relative_to(base) or data.suffix != ".npz":
        raise ValueError("data must point to an NPZ file in the configuration directory")
    project = identifier(settings.pop("project", "default"))
    run = identifier(settings.pop("run_id", "audit"))
    return project, run, data, Settings.parse(settings)
