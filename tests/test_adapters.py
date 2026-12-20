import numpy as np
import pytest

from blindspot.adapters import CallbackAdapter, Dataset, PipelineAdapter, TorchAdapter


def test_callback_batching_and_data_order():
    data = Dataset(["alpha", "beta", "gamma"], ["some", "short", "text"], labels=[1, 0, 1])
    sizes = []

    def predict(batch):
        sizes.append(len(batch))
        x = np.array([[len(v), 1] for v in batch])
        return {"probabilities": x / x.sum(1, keepdims=True), "embeddings": x}

    b = CallbackAdapter(predict, batch_size=2).extract(data)
    assert b.ids == tuple(data.ids)
    assert sizes == [2, 1]
    assert b.embeddings[:, 0].tolist() == [4, 5, 4]
    assert b.labels.tolist() == [1, 0, 1]
    assert b.metadata[0]["input"] == "some"
    with pytest.raises(ValueError):
        CallbackAdapter(lambda xs: {"logits": np.zeros((len(xs), 2))}).extract(data)
    with pytest.raises(ValueError):
        Dataset(["only"], ["one", "two"])


@pytest.mark.optional
def test_torch_hook_captures_layer_and_restores_state():
    torch = pytest.importorskip("torch")
    torch.manual_seed(33)
    model = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.ReLU(), torch.nn.Linear(7, 2))
    model.train()
    model[0].eval()
    x = torch.randn(9, 3)
    src = Dataset([f"x{i}" for i in range(9)], x)
    a = TorchAdapter(model, layer="1", batch_size=4).extract(src)
    np.testing.assert_allclose(a.embeddings, model[:2](x).detach().numpy(), atol=1e-6)
    np.testing.assert_allclose(a.logits, model(x).detach().numpy(), atol=1e-6)
    assert not model[1]._forward_hooks
    assert model.training and not model[0].training
    assert a.labels is None
    with pytest.raises(ValueError, match="layer"):
        TorchAdapter(model, layer="bad").extract(src)


@pytest.mark.optional
def test_torch_hook_removed_on_error_and_repeated_calls_rejected():
    torch = pytest.importorskip("torch")
    shared = torch.nn.ReLU()
    model = torch.nn.Sequential(shared, shared)
    dataset = Dataset(["a", "b"], torch.eye(2))
    with pytest.raises(ValueError, match="once"):
        TorchAdapter(model, layer="0").extract(dataset)
    assert not shared._forward_hooks and model.training


@pytest.mark.optional
def test_huggingface_uses_real_local_text_pipeline(tmp_path):
    pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "blue"]))
    tokenizer = hf.BertTokenizer(str(vocab), model_max_length=32)
    config = hf.BertConfig(
        vocab_size=8,
        num_labels=2,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        num_hidden_layers=1,
    )
    pipe = hf.pipeline(
        "text-classification",
        model=hf.BertForSequenceClassification(config),
        tokenizer=tokenizer,
        device=-1,
    )
    texts = ["a red", "blue"]
    adapter = PipelineAdapter(
        pipe, lambda batch: np.array([[len(s), 1] for s in batch]), batch_size=2
    )
    pipe.model.train()
    result = adapter.extract(Dataset(["r", "b"], texts))
    assert pipe.model.training
    pipe.model.eval()
    assert result.probabilities.shape == (2, 2)
    for row, reference in zip(result.probabilities, pipe(texts, top_k=None), strict=True):
        for score in reference:
            assert row[config.label2id[score["label"]]] == pytest.approx(score["score"])
