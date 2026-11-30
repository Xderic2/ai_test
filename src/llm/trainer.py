"""The training loop: AdamW, cosine LR schedule, mixed precision, gradient accumulation,
periodic evaluation and checkpointing."""

import json
import logging
import math
import shutil
import time
from pathlib import Path

import torch

from llm.config import ModelConfig, TrainConfig, config_from_dict
from llm.data import TOKENIZER_FILE, TokenDataset, load_datasets, load_meta
from llm.model import LanguageModel
from llm.utils import (
    autocast_context,
    load_checkpoint,
    resolve_device,
    resolve_dtype,
    save_checkpoint,
    set_seed,
)

logger = logging.getLogger(__name__)

LATEST_CKPT = "latest.pt"
BEST_CKPT = "best.pt"
METRICS_FILE = "metrics.jsonl"


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to ``min_lr``."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    datasets: dict[str, TokenDataset],
    cfg: TrainConfig,
    device: torch.device,
    ctx,
) -> dict[str, float]:
    """Average loss over ``eval_iters`` random batches of each split."""
    model.eval()
    out = {}
    for split, dataset in datasets.items():
        losses = torch.zeros(cfg.eval_iters)
        for i in range(cfg.eval_iters):
            x, y = dataset.get_batch(cfg.batch_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> Path:
    """Train a model and return the path of the best checkpoint."""
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    dtype = resolve_dtype(train_cfg.dtype, device)
    ctx = autocast_context(device, dtype)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Vocabulary size always comes from the prepared dataset.
    meta = load_meta(train_cfg.data_dir)
    model_cfg.vocab_size = meta["vocab_size"]
    # Keep the tokenizer next to the checkpoints so generation is self-contained.
    shutil.copy(Path(train_cfg.data_dir) / TOKENIZER_FILE, out_dir / TOKENIZER_FILE)

    start_step, best_val_loss = 0, float("inf")
    checkpoint = None
    latest_path = out_dir / LATEST_CKPT
    if train_cfg.resume and latest_path.exists():
        logger.info("Resuming from %s", latest_path)
        checkpoint = load_checkpoint(latest_path, map_location=device)
        model_cfg = config_from_dict(ModelConfig, checkpoint["model_config"])
        start_step = checkpoint["step"] + 1
        best_val_loss = checkpoint["best_val_loss"]

    model = LanguageModel(model_cfg).to(device)
    optimizer = model.configure_optimizer(
        train_cfg.weight_decay,
        train_cfg.learning_rate,
        (train_cfg.beta1, train_cfg.beta2),
        device.type,
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        del checkpoint

    logger.info(
        "Model: %.2fM parameters (excluding embeddings) | device=%s dtype=%s",
        model.num_parameters() / 1e6,
        device,
        str(dtype).removeprefix("torch."),
    )
    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * model_cfg.block_size
    logger.info("Tokens per optimizer step: %s", f"{tokens_per_step:,}")

    # GradScaler is only needed for float16; bfloat16 has float32's exponent range.
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    train_model = torch.compile(model) if train_cfg.compile else model

    datasets = load_datasets(train_cfg.data_dir, model_cfg.block_size)
    metrics_file = (out_dir / METRICS_FILE).open("a", encoding="utf-8")

    def log_metrics(**values) -> None:
        metrics_file.write(json.dumps(values) + "\n")
        metrics_file.flush()

    train_model.train()
    x, y = datasets["train"].get_batch(train_cfg.batch_size, device)
    t0 = time.perf_counter()
    try:
        for step in range(start_step, train_cfg.max_steps + 1):
            lr = get_lr(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
                losses = estimate_loss(train_model, datasets, train_cfg, device, ctx)
                logger.info(
                    "step %d | train loss %.4f | val loss %.4f",
                    step,
                    losses["train"],
                    losses["val"],
                )
                log_metrics(step=step, lr=lr, **{f"{k}_loss": v for k, v in losses.items()})
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    save_checkpoint(
                        out_dir / BEST_CKPT,
                        model,
                        optimizer,
                        model_cfg,
                        train_cfg,
                        step,
                        best_val_loss,
                    )
                if step > start_step:
                    save_checkpoint(
                        latest_path, model, optimizer, model_cfg, train_cfg, step, best_val_loss
                    )
            if step == train_cfg.max_steps:
                break

            # Gradient accumulation simulates a larger batch than fits in memory.
            for _ in range(train_cfg.grad_accum_steps):
                with ctx:
                    _, loss = train_model(x, y)
                    loss = loss / train_cfg.grad_accum_steps
                # Prefetch the next batch while the GPU works on this one.
                x, y = datasets["train"].get_batch(train_cfg.batch_size, device)
                scaler.scale(loss).backward()

            if train_cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if step % train_cfg.log_interval == 0:
                dt = time.perf_counter() - t0
                t0 = time.perf_counter()
                steps_done = train_cfg.log_interval if step > start_step else 1
                train_loss = loss.item() * train_cfg.grad_accum_steps
                logger.info(
                    "step %d | loss %.4f | lr %.2e | %.0f tok/s",
                    step,
                    train_loss,
                    lr,
                    tokens_per_step * steps_done / dt,
                )
                log_metrics(step=step, lr=lr, loss=train_loss)
    except KeyboardInterrupt:
        logger.warning("Interrupted; saving %s", latest_path)
        save_checkpoint(latest_path, model, optimizer, model_cfg, train_cfg, step, best_val_loss)
    finally:
        metrics_file.close()

    logger.info("Done. Best val loss %.4f -> %s", best_val_loss, out_dir / BEST_CKPT)
    return out_dir / BEST_CKPT
