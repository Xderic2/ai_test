import pytest
import torch

from llm.config import ModelConfig
from llm.model import LanguageModel, apply_rope, precompute_rope


@pytest.fixture
def config() -> ModelConfig:
    return ModelConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=32)


def test_forward_shapes_and_loss(config: ModelConfig) -> None:
    model = LanguageModel(config)
    idx = torch.randint(0, config.vocab_size, (3, config.block_size))
    targets = torch.randint(0, config.vocab_size, (3, config.block_size))
    logits, loss = model(idx, targets)
    assert logits.shape == (3, config.block_size, config.vocab_size)
    # An untrained model should be close to uniform: loss ~ ln(vocab_size).
    assert abs(loss.item() - torch.log(torch.tensor(50.0)).item()) < 0.5


def test_inference_returns_last_position_only(config: ModelConfig) -> None:
    logits, loss = LanguageModel(config)(torch.zeros(2, 5, dtype=torch.long))
    assert logits.shape == (2, 1, config.vocab_size)
    assert loss is None


def test_causality(config: ModelConfig) -> None:
    """Changing a future token must not change earlier logits."""
    model = LanguageModel(config).eval()
    a = torch.randint(0, config.vocab_size, (1, 10))
    b = a.clone()
    b[0, -1] = (a[0, -1] + 1) % config.vocab_size
    logits_a, _ = model(a, a)
    logits_b, _ = model(b, b)
    torch.testing.assert_close(logits_a[:, :-1], logits_b[:, :-1])


def test_weight_tying(config: ModelConfig) -> None:
    model = LanguageModel(config)
    assert model.lm_head.weight is model.tok_emb.weight


def test_rope_preserves_norm() -> None:
    cos, sin = precompute_rope(head_dim=8, max_seq_len=10)
    x = torch.randn(1, 2, 10, 8)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_generate_length(config: ModelConfig) -> None:
    model = LanguageModel(config).eval()
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=20, top_k=5)
    assert out.shape == (1, 23)  # longer than block_size: context is cropped internally


def test_model_overfits_single_batch(config: ModelConfig) -> None:
    """Sanity check that gradients flow: the model should memorize one tiny batch."""
    torch.manual_seed(0)
    model = LanguageModel(config)
    optimizer = model.configure_optimizer(0.0, 1e-2, (0.9, 0.95), "cpu")
    x = torch.randint(0, config.vocab_size, (2, config.block_size))
    y = torch.roll(x, -1, dims=1)
    for _ in range(100):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        ModelConfig(n_embd=30, n_head=4)
    with pytest.raises(ValueError):
        ModelConfig(n_head=6, n_kv_head=4)
