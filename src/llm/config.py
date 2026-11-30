"""Configuration dataclasses and helpers for loading them from JSON files and the CLI.

Precedence (lowest to highest): dataclass defaults -> JSON config file -> CLI flags.
"""

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass
class ModelConfig:
    """Architecture hyperparameters (Llama/Mistral-style decoder-only transformer)."""

    vocab_size: int = 50304  # overwritten from the dataset's meta.json at train time
    block_size: int = 256  # maximum context length in tokens
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 6  # < n_head enables grouped-query attention (GQA)
    n_embd: int = 384
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    ffn_multiple_of: int = 64  # round the SwiGLU hidden size up to a multiple of this
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("head dimension (n_embd / n_head) must be even for RoPE")


@dataclass
class TrainConfig:
    """Optimization and bookkeeping hyperparameters."""

    data_dir: str = "data/shakespeare_char"
    out_dir: str = "checkpoints/shakespeare_char"
    # batch: tokens per optimizer step = batch_size * grad_accum_steps * block_size
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 5000
    # AdamW + cosine schedule with linear warmup
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # evaluation / logging / checkpointing
    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 10
    # runtime
    device: str = "auto"  # auto | cpu | cuda | cuda:0 | mps
    dtype: str = "auto"  # auto | float32 | bfloat16 | float16
    compile: bool = False  # torch.compile (needs Triton; usually Linux + CUDA)
    seed: int = 1337
    resume: bool = False  # resume from <out_dir>/latest.pt if it exists


def _parse_bool(value: str) -> bool:
    if value.lower() in {"1", "true", "yes", "y", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def add_dataclass_args(parser: argparse.ArgumentParser, cls: type, group_name: str) -> None:
    """Add one ``--field-name`` flag per dataclass field.

    Defaults are suppressed so that only flags the user actually passes override the config.
    """
    group = parser.add_argument_group(group_name)
    for f in dataclasses.fields(cls):
        arg_type = _parse_bool if f.type is bool else f.type
        group.add_argument(
            f"--{f.name.replace('_', '-')}",
            dest=f"{group_name}.{f.name}",
            type=arg_type,
            default=argparse.SUPPRESS,
            metavar=f.type.__name__.upper(),
            help=f"(default: {f.default})",
        )


def build_configs(args: argparse.Namespace) -> tuple[ModelConfig, TrainConfig]:
    """Merge defaults, an optional ``--config`` JSON file and CLI overrides."""
    values: dict[str, dict[str, Any]] = {"model": {}, "train": {}}

    config_path = getattr(args, "config", None)
    if config_path:
        file_values = json.loads(Path(config_path).read_text(encoding="utf-8"))
        unknown = set(file_values) - set(values)
        if unknown:
            raise ValueError(f"Unknown top-level config sections: {sorted(unknown)}")
        for section, section_values in file_values.items():
            values[section].update(section_values)

    for key, value in vars(args).items():
        if "." in key:
            section, name = key.split(".", 1)
            values[section][name] = value

    return ModelConfig(**values["model"]), TrainConfig(**values["train"])


def config_from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a dataclass from a dict, ignoring keys it doesn't know (forward compatibility)."""
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})
