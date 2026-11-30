"""CLI: train a model.

Examples:
    llm-train --config configs/shakespeare_char.json
    llm-train --config configs/debug.json --max-steps 50 --device cpu
"""

import argparse
import dataclasses
import json
import logging

from llm.config import ModelConfig, TrainConfig, add_dataclass_args, build_configs
from llm.trainer import train
from llm.utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", help="JSON file with optional 'model' and 'train' sections")
    add_dataclass_args(parser, ModelConfig, "model")
    add_dataclass_args(parser, TrainConfig, "train")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    model_cfg, train_cfg = build_configs(parse_args(argv))
    logger.info("Model config: %s", json.dumps(dataclasses.asdict(model_cfg)))
    logger.info("Train config: %s", json.dumps(dataclasses.asdict(train_cfg)))
    train(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
