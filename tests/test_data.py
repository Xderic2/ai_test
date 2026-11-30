from pathlib import Path

import pytest
import torch

from llm.config import TrainConfig
from llm.data import load_datasets, load_meta, prepare_dataset
from llm.tokenizer import CharTokenizer, load_tokenizer
from llm.trainer import get_lr


def test_char_tokenizer_roundtrip() -> None:
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    with pytest.raises(ValueError):
        tok.encode("Z")


def test_prepare_and_sample(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdefghij" * 100, encoding="utf-8")
    out_dir = tmp_path / "data"

    meta = prepare_dataset(corpus, out_dir, "char", val_fraction=0.1)
    assert meta["vocab_size"] == 10
    assert meta["train_tokens"] + meta["val_tokens"] == 1000
    assert load_meta(out_dir)["dtype"] == "uint16"
    assert load_tokenizer(out_dir / "tokenizer.json").decode([0, 1, 2]) == "abc"

    datasets = load_datasets(out_dir, block_size=8)
    x, y = datasets["train"].get_batch(4, torch.device("cpu"))
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == torch.long
    # Targets are inputs shifted by one token.
    torch.testing.assert_close(x[:, 1:], y[:, :-1])


def test_lr_schedule() -> None:
    cfg = TrainConfig(learning_rate=1.0, min_lr=0.1, warmup_steps=10, max_steps=110)
    assert get_lr(0, cfg) == pytest.approx(0.1)
    assert get_lr(9, cfg) == pytest.approx(1.0)
    assert get_lr(60, cfg) == pytest.approx(0.55)
    assert get_lr(110, cfg) == pytest.approx(0.1)
