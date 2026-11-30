"""CLI: sample text from a trained checkpoint.

Example:
    llm-generate --checkpoint checkpoints/shakespeare_char/best.pt --prompt "ROMEO:"
"""

import argparse
import logging
from pathlib import Path

import torch

from llm.config import ModelConfig, config_from_dict
from llm.data import TOKENIZER_FILE
from llm.model import LanguageModel
from llm.tokenizer import load_tokenizer
from llm.utils import load_checkpoint, resolve_device, set_seed, setup_logging

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--tokenizer", type=Path, help="tokenizer.json (default: next to the checkpoint)"
    )
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy decoding")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


def load_model(checkpoint_path: Path, device: torch.device) -> LanguageModel:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = LanguageModel(config_from_dict(ModelConfig, checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def main(argv: list[str] | None = None) -> None:
    setup_logging(logging.WARNING)
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)

    model = load_model(args.checkpoint, device)
    tokenizer = load_tokenizer(args.tokenizer or args.checkpoint.parent / TOKENIZER_FILE)

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise SystemExit("The prompt must encode to at least one token.")
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for i in range(args.num_samples):
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(tokenizer.decode(out[0].tolist()))
        if i < args.num_samples - 1:
            print("-" * 60)


if __name__ == "__main__":
    main()
