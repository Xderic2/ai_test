"""A small decoder-only language model trained from scratch with PyTorch."""

from llm.config import ModelConfig, TrainConfig
from llm.model import LanguageModel

__all__ = ["LanguageModel", "ModelConfig", "TrainConfig"]
__version__ = "0.1.0"
