"""Batched adapters for trusted in-process models. No model deserialization."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from .core import Batch, Metadata, positive_int


@dataclass(frozen=True)
class Dataset:
    """Indexable model inputs. Supplying metadata is optional. Strings retain their text."""

    ids: Sequence[str]
    inputs: Any
    labels: ArrayLike | None = None
    metadata: Sequence[Metadata] | None = None

    def __post_init__(self) -> None:
        n = len(self.ids)
        if not n or len(self.inputs) != n or len(set(self.ids)) != n:
            raise ValueError("provide a unique ID for every input")
        if self.metadata is not None and len(self.metadata) != n:
            raise ValueError("metadata must match input length")


class Adapter(Protocol):
    def extract(self, data: Dataset) -> Batch: ...


class CallbackAdapter:
    """Call a batch function that returns embeddings and either logits or probabilities."""

    def __init__(self, predict: Callable[[Any], Mapping[str, ArrayLike]], batch_size: int = 64):
        self.predict = predict
        self.batch_size = positive_int(batch_size, "batch_size")

    def extract(self, data: Dataset) -> Batch:
        blocks = []
        for start in range(0, len(data.ids), self.batch_size):
            part = slice(start, start + self.batch_size)
            inputs = data.inputs[part]
            values = self.predict(inputs)
            if not isinstance(values, Mapping) or "embeddings" not in values:
                raise ValueError("callback must return embeddings and logits or probabilities")
            metadata: list[Metadata] = (
                [{} for _ in inputs]
                if data.metadata is None
                else [dict(v) for v in data.metadata[part]]
            )
            for item, meta in zip(inputs, metadata, strict=True):
                if isinstance(item, str):
                    meta.setdefault("input", item)
            blocks.append(
                Batch(
                    data.ids[part],
                    values["embeddings"],
                    logits=values.get("logits"),
                    probabilities=values.get("probabilities"),
                    metadata=metadata,
                )
            )
        return Batch(
            data.ids,
            np.concatenate([b.embeddings for b in blocks]),
            logits=np.concatenate([b.logits for b in blocks]),
            probabilities=np.concatenate([b.probabilities for b in blocks]),
            labels=data.labels,
            metadata=[row for b in blocks for row in b.metadata],
        )


class TorchAdapter:
    """Extract logits and one module's output from a trusted PyTorch classifier.

    The caller owns device placement and preprocessing. Inputs can be tensors or
    indexable examples converted by the optional collate function. The hook must
    return a tensor with batch dimension first exactly once per forward pass.
    """

    def __init__(
        self,
        model: Any,
        layer: str,
        *,
        batch_size: int = 32,
        collate: Callable[[Any], Any] | None = None,
        pooling: str = "flatten",
    ):
        self.model = model
        self.layer = layer
        self.batch_size = positive_int(batch_size, "batch_size")
        self.collate = collate
        if pooling not in ("flatten", "spatial_mean"):
            raise ValueError("pooling must be flatten or spatial_mean")
        self.pooling = pooling

    def extract(self, data: Dataset) -> Batch:
        import torch

        modules = dict(self.model.named_modules())
        if self.layer not in modules:
            raise ValueError("unknown layer. Use a name from model.named_modules()")
        states = {m: m.training for m in self.model.modules()}
        captured = []

        def capture(module: Any, inputs: Any, output: Any) -> None:
            if not torch.is_tensor(output) or output.ndim < 2:
                raise ValueError("choose a layer returning a batched tensor")
            feature = output.detach()
            if self.pooling == "spatial_mean" and feature.ndim > 2:
                feature = feature.flatten(2).mean(-1)
            captured.append(feature.flatten(1).clone())

        def infer(items: Any) -> Mapping[str, ArrayLike]:
            captured.clear()
            if self.collate is not None:
                inputs = self.collate(items)
            elif torch.is_tensor(items):
                inputs = items
            else:
                inputs = torch.utils.data.default_collate(items)
            logits = self.model(**inputs) if isinstance(inputs, Mapping) else self.model(inputs)
            if hasattr(logits, "logits"):
                logits = logits.logits
            if len(captured) != 1 or not torch.is_tensor(logits):
                raise ValueError("expected tensor logits and a layer invoked exactly once")
            return {
                "logits": logits.detach().to(device="cpu", dtype=torch.float64).numpy(),
                "embeddings": captured[0].to(device="cpu", dtype=torch.float64).numpy(),
            }

        handle = modules[self.layer].register_forward_hook(capture)
        try:
            self.model.eval()
            with torch.inference_mode():
                return CallbackAdapter(infer, self.batch_size).extract(data)
        finally:
            handle.remove()
            for module, training in states.items():
                module.training = training


class PipelineAdapter:
    """Hugging Face single-label text pipeline plus user-supplied frozen embeddings."""

    def __init__(
        self, pipeline: Any, embed: Callable[[list[str]], ArrayLike], batch_size: int = 16
    ):
        self.pipeline = pipeline
        self.embed = embed
        self.batch_size = positive_int(batch_size, "batch_size")

    def extract(self, data: Dataset) -> Batch:
        classes = self.pipeline.model.config.label2id
        if not classes or sorted(classes.values()) != list(range(len(classes))):
            raise ValueError("pipeline must expose a continuous label2id mapping")

        def infer(items: Any) -> Mapping[str, ArrayLike]:
            texts = list(items)
            rows = self.pipeline(texts, top_k=None, batch_size=self.batch_size, truncation=True)
            p = np.full((len(texts), len(classes)), np.nan)
            for i, row in enumerate(rows):
                for label in row:
                    p[i, classes[label["label"]]] = label["score"]
            return {"embeddings": self.embed(texts), "probabilities": p}

        import torch

        model = self.pipeline.model
        states = {m: m.training for m in model.modules()}
        try:
            model.eval()
            with torch.inference_mode():
                return CallbackAdapter(infer, self.batch_size).extract(data)
        finally:
            for module, training in states.items():
                module.training = training
