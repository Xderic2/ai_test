"""Dataset preparation (text -> token ids on disk) and random batch sampling."""

import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import torch

from llm.tokenizer import build_tokenizer, save_tokenizer

logger = logging.getLogger(__name__)

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

TRAIN_FILE = "train.bin"
VAL_FILE = "val.bin"
META_FILE = "meta.json"
TOKENIZER_FILE = "tokenizer.json"


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it already exists."""
    if dest.exists():
        logger.info("Using cached %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL or user-supplied
    tmp.replace(dest)
    return dest


def prepare_dataset(
    input_path: Path,
    out_dir: Path,
    tokenizer_kind: str = "char",
    val_fraction: float = 0.1,
) -> dict:
    """Tokenize a text file and write ``train.bin``/``val.bin`` plus tokenizer and metadata."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    text = input_path.read_text(encoding="utf-8")
    tokenizer = build_tokenizer(tokenizer_kind, text)
    ids = tokenizer.encode(text)

    # uint16 halves disk/memory use and is enough for vocabularies up to 65,535 tokens.
    dtype = np.uint16 if tokenizer.vocab_size < 2**16 else np.uint32
    split = int(len(ids) * (1.0 - val_fraction))
    train_ids = np.asarray(ids[:split], dtype=dtype)
    val_ids = np.asarray(ids[split:], dtype=dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(out_dir / TRAIN_FILE)
    val_ids.tofile(out_dir / VAL_FILE)
    save_tokenizer(tokenizer, out_dir / TOKENIZER_FILE)

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": np.dtype(dtype).name,
        "tokenizer": tokenizer_kind,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "source": str(input_path),
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Wrote %s train / %s val tokens (vocab %d) to %s",
        f"{len(train_ids):,}",
        f"{len(val_ids):,}",
        tokenizer.vocab_size,
        out_dir,
    )
    return meta


def load_meta(data_dir: str | Path) -> dict:
    path = Path(data_dir) / META_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `llm-prepare` (prepare_data.py) first.")
    return json.loads(path.read_text(encoding="utf-8"))


class TokenDataset:
    """Samples random (input, target) windows from a flat binary file of token ids.

    The file is memory-mapped, so datasets larger than RAM work. Targets are the inputs
    shifted one position to the right (next-token prediction).
    """

    def __init__(self, path: str | Path, dtype: str, block_size: int) -> None:
        self.path = Path(path)
        self.dtype = np.dtype(dtype)
        self.block_size = block_size
        self.num_tokens = self.path.stat().st_size // self.dtype.itemsize
        if self.num_tokens <= block_size + 1:
            raise ValueError(
                f"{self.path} has {self.num_tokens} tokens; need more than block_size+1 "
                f"({block_size + 1}). Reduce block_size or use more data."
            )

    def get_batch(
        self, batch_size: int, device: torch.device, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Re-open the memmap each call to avoid a known memory growth issue with long-lived maps.
        data = np.memmap(self.path, dtype=self.dtype, mode="r")
        starts = torch.randint(
            self.num_tokens - self.block_size - 1, (batch_size,), generator=generator
        ).tolist()
        x = torch.stack(
            [torch.from_numpy(data[i : i + self.block_size].astype(np.int64)) for i in starts]
        )
        y = torch.stack(
            [
                torch.from_numpy(data[i + 1 : i + 1 + self.block_size].astype(np.int64))
                for i in starts
            ]
        )
        if device.type == "cuda":
            # Pinned memory + non_blocking overlaps the host->device copy with compute.
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
                device, non_blocking=True
            )
        return x.to(device), y.to(device)


def load_datasets(data_dir: str | Path, block_size: int) -> dict[str, TokenDataset]:
    meta = load_meta(data_dir)
    data_dir = Path(data_dir)
    return {
        "train": TokenDataset(data_dir / TRAIN_FILE, meta["dtype"], block_size),
        "val": TokenDataset(data_dir / VAL_FILE, meta["dtype"], block_size),
    }
