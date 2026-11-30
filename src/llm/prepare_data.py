"""CLI: download/read a text corpus, tokenize it and write train/val splits.

Examples:
    llm-prepare                                   # Tiny Shakespeare, character tokenizer
    llm-prepare --tokenizer gpt2 --out-dir data/shakespeare_bpe
    llm-prepare --input my_corpus.txt --out-dir data/my_corpus
"""

import argparse
from pathlib import Path

from llm.data import TINY_SHAKESPEARE_URL, download, prepare_dataset
from llm.utils import setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--input", type=Path, help="Local UTF-8 text file (default: download Tiny Shakespeare)"
    )
    parser.add_argument(
        "--url", default=TINY_SHAKESPEARE_URL, help="URL used when --input is unset"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/shakespeare_char"))
    parser.add_argument("--tokenizer", choices=["char", "gpt2"], default="char")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    args = parse_args(argv)
    input_path = args.input or download(args.url, args.out_dir / "input.txt")
    prepare_dataset(input_path, args.out_dir, args.tokenizer, args.val_fraction)


if __name__ == "__main__":
    main()
