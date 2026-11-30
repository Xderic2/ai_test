# ai_test — training a small LLM from scratch

A small, readable **decoder-only transformer** (the architecture family behind Llama and Mistral),
trained from scratch in **PyTorch**. It is meant for learning: every piece, from tokenization to
sampling, is in plain code you can read in an afternoon.

## Features

| Area | What's used | Why |
|---|---|---|
| Framework | PyTorch 2.x | The de facto standard for LLM research and training |
| Normalization | RMSNorm (pre-norm) | Cheaper than LayerNorm and used by Llama/Mistral |
| Positions | Rotary embeddings (RoPE) | Relative positions with no learned position table |
| Feed-forward | SwiGLU | Better quality per parameter than a GELU MLP |
| Attention | `scaled_dot_product_attention` + optional grouped-query attention (GQA) | Uses FlashAttention kernels on GPU; GQA shrinks the KV projections |
| Training | AdamW, warmup + cosine LR, gradient clipping, gradient accumulation | Standard recipe for stable LLM training |
| Precision | bf16/fp16 autocast on CUDA (GradScaler for fp16) | Roughly 2× faster and half the activation memory |
| Data | Memory-mapped `uint16` token files | Works for datasets larger than RAM |
| Checkpoints | Atomic saves, `best.pt` + `latest.pt`, resume support, `weights_only` loading | Safe to interrupt; safe to load |

## Project layout

```
.
├── configs/                  # Experiment configs (JSON)
│   ├── debug.json            #   tiny model, runs on CPU in under a minute
│   ├── shakespeare_char.json #   ~10M params, character-level (GPU recommended)
│   └── shakespeare_bpe.json  #   GPT-2 BPE tokenizer, uses GQA
├── src/llm/
│   ├── config.py             # ModelConfig / TrainConfig dataclasses + JSON/CLI merging
│   ├── tokenizer.py          # Character tokenizer and GPT-2 BPE (tiktoken)
│   ├── data.py               # Text -> train.bin/val.bin, random batch sampling
│   ├── model.py              # The transformer (RMSNorm, RoPE, attention, SwiGLU, generate)
│   ├── trainer.py            # Training loop, evaluation, LR schedule, checkpointing
│   ├── utils.py              # Seeding, device/dtype selection, checkpoint I/O, logging
│   ├── prepare_data.py       # CLI: llm-prepare
│   ├── train.py              # CLI: llm-train
│   └── generate.py           # CLI: llm-generate
├── tests/                    # pytest unit tests
└── pyproject.toml            # Dependencies, entry points, ruff + pytest settings
```

## Setup

Requires **Python 3.10+**.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

# Install PyTorch first. Pick the right command for your GPU at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU (CUDA 12.6)
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only

pip install -e ".[dev,bpe]"   # this project (editable) + pytest/ruff + tiktoken
```

## Quick start

```bash
# 1. Download Tiny Shakespeare (~1 MB) and tokenize it at the character level
llm-prepare

# 2. Train. Start with the debug config to check everything works (about 30 s on CPU)
llm-train --config configs/debug.json

# 3. Generate text
llm-generate --checkpoint checkpoints/debug/best.pt --prompt "ROMEO:" --max-new-tokens 300
```

For a model that writes convincing pseudo-Shakespeare, train the full config, ideally on a GPU:

```bash
llm-train --config configs/shakespeare_char.json
llm-generate --checkpoint checkpoints/shakespeare_char/best.pt --prompt "ROMEO:"
```

On a modern GPU this takes a few minutes and should reach a validation loss of about 1.5.

### Using your own data

```bash
llm-prepare --input path/to/corpus.txt --out-dir data/my_corpus --tokenizer gpt2
llm-train --config configs/shakespeare_bpe.json --data-dir data/my_corpus --out-dir checkpoints/my_corpus
```

Use `--tokenizer char` for small or unusual-alphabet corpora. Use `--tokenizer gpt2` (BPE,
50,257-token vocabulary) for real-world English text; it needs more data to train well.

## Configuration

Settings are applied in this order, with later ones winning:
**dataclass defaults** (`src/llm/config.py`) → **`--config` JSON** → **CLI flags**.
Every config field is also a CLI flag:

```bash
llm-train --config configs/shakespeare_char.json --n-layer 8 --learning-rate 6e-4 --device cuda
llm-train --help   # lists all options with their defaults
```

Useful options:

| Flag | Meaning |
|---|---|
| `--batch-size`, `--grad-accum-steps` | Effective batch = `batch_size × grad_accum_steps × block_size` tokens |
| `--n-kv-head` | Set lower than `--n-head` for grouped-query attention |
| `--dtype` | `auto` (bf16 on modern GPUs), `float32`, `bfloat16`, `float16` |
| `--compile true` | `torch.compile` for a speedup. Needs Triton (Linux + CUDA); usually unavailable on Windows |
| `--resume true` | Continue from `<out_dir>/latest.pt` (also written on Ctrl+C) |

### Outputs

Each run writes to its `out_dir`:

- `best.pt`: the checkpoint with the lowest validation loss
- `latest.pt`: the most recent checkpoint, used for resuming
- `tokenizer.json`: copied from the dataset, so the folder is self-contained
- `metrics.jsonl`: one JSON line per log or eval step, easy to plot with pandas

## Development

```bash
pytest            # unit tests: shapes, causality, RoPE, overfitting one batch, data pipeline, LR schedule
ruff check .      # lint
ruff format .     # format
```

## Where to go next

1. **Scale the data.** Tiny Shakespeare is 1 MB. Try [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) or [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) with the BPE tokenizer.
2. **Multi-GPU.** Wrap the model in `DistributedDataParallel` (or FSDP) and launch with `torchrun`.
3. **Experiment tracking.** Log `metrics.jsonl` values to Weights & Biases or TensorBoard.
4. **KV cache.** Generation currently recomputes the full context each step. A KV cache makes it O(n).
5. **Fine-tuning.** Once you have a base model, try instruction tuning or LoRA. For pretrained
   models, the Hugging Face `transformers` + `peft` ecosystem is the standard toolkit.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Su et al., [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021)
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020)
- Touvron et al., [Llama 2](https://arxiv.org/abs/2307.09288) (2023); Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023)
- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), the inspiration for the data format and training loop
