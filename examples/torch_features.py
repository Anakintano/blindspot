"""Train a tiny CPU classifier and audit hidden features from a trusted live model."""

import numpy as np
import torch
from torch import nn

from blindspot import Auditor, SliceConfig
from blindspot.adapters import Dataset, TorchAdapter


def run():
    torch.manual_seed(19)
    train_x = torch.randn(384, 4)
    train_y = (train_x[:, 0] + 0.4 * train_x[:, 1] > 0).long()
    model = nn.Sequential(nn.Linear(4, 12), nn.ReLU(), nn.Linear(12, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(60):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(train_x), train_y)
        loss.backward()
        optimizer.step()

    # Independently generated inputs. A shifted sensor corrupts one coordinate.
    x = torch.randn(1200, 4)
    y = (x[:, 0] + 0.4 * x[:, 1] > 0).long()
    shifted = torch.rand(len(y)) < 0.2
    x[shifted, 0] += 3
    data = Dataset(
        ids=[f"reading-{i}" for i in range(len(x))],
        inputs=x,
        labels=y.numpy(),
        metadata=[{"device": "shifted" if flag else "original"} for flag in shifted.tolist()],
    )
    # "1" is the ReLU named in dict(model.named_modules()). Shapes must start with N.
    size = 64
    batch = TorchAdapter(model, layer="1", batch_size=size).extract(data)
    assert model.training  # The temporary hook was removed and training mode restored.
    with torch.inference_mode():
        # Match matrix shapes for exact float32 checks. A single larger matmul
        # may accumulate in a different order. Check full-batch decisions too.
        parts = x.split(size)
        hidden = torch.cat([model[:2](part) for part in parts])
        logits = torch.cat([model(part) for part in parts])
        np.testing.assert_array_equal(batch.embeddings, hidden.numpy())
        np.testing.assert_array_equal(batch.logits, logits.numpy())
        np.testing.assert_array_equal(batch.predictions, model(x).argmax(1).numpy())
    result = Auditor(
        dataset=batch,
        config=SliceConfig(k=5, dimensions=6),
        seed=19,
        model_name="Small MLP",
        dataset_name="Synthetic sensor readings",
    ).run()
    print("hidden matrix", batch.embeddings.shape)
    for row in result.snapshot()["slices"]:
        print(row["group"], row["status"], row["n"], row["description"])
    return result


if __name__ == "__main__":
    run()
