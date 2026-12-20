"""Audit a deliberately limited text classifier on generated queries, offline."""

import numpy as np

from blindspot import Auditor, SliceConfig
from blindspot.adapters import CallbackAdapter, Dataset

WORDS = ("book", "novel", "album", "song", "read", "play", "borrow", "find")


def predict(texts):
    """The embedding sees synonyms. The keyword classifier recognizes only 'album'."""
    x = np.array([[float(word in text.split()) for word in WORDS] for text in texts])
    score = 2 * x[:, WORDS.index("album")] - 1
    return {"embeddings": x, "logits": np.column_stack((-score, score))}


def run():
    rng = np.random.default_rng(23)
    queries, labels = [], []
    for i in range(900):
        is_music = int(rng.integers(2))
        noun = rng.choice(["album", "song"] if is_music else ["book", "novel"])
        verb = rng.choice(["find", "play"] if is_music else ["borrow", "read"])
        queries.append(f"{verb} the {noun} with catalog number {i}")
        labels.append(is_music)
    # Repeated templates are intentional in this software demo. They do not
    # establish generalization to new language, users or collections.
    result = Auditor(
        model=CallbackAdapter(predict, batch_size=32),
        dataset=Dataset([f"text-{i}" for i in range(len(labels))], queries, labels),
        task="text_classification",
        model_name="Keyword model",
        dataset_name="Synthetic catalog",
        class_names=["Books", "Music"],
        seed=23,
        config=SliceConfig(k=4, dimensions=3),
    ).run()
    doc = result.snapshot()
    for item in doc["slices"]:
        print(item["group"], item["status"], item["errors"], "errors")
        if item["status"] == "confirmed":
            print(
                next(
                    row["metadata"]["input"]
                    for row in doc["samples"]
                    if row["group"] == item["group"] and not row["correct"]
                )
            )
    return result


if __name__ == "__main__":
    run()
