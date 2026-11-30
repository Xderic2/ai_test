"""Tokenizers: a dependency-free character tokenizer and a GPT-2 BPE wrapper (tiktoken)."""

import json
from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def to_dict(self) -> dict: ...


class CharTokenizer:
    """Maps each distinct character in the training text to an integer id."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as e:
            raise ValueError(f"Character {e.args[0]!r} is not in the tokenizer vocabulary") from e

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def to_dict(self) -> dict:
        return {"type": "char", "chars": self.chars}


class TiktokenTokenizer:
    """Byte-pair encoding via OpenAI's ``tiktoken`` (``pip install -e .[bpe]``)."""

    def __init__(self, encoding_name: str = "gpt2") -> None:
        try:
            import tiktoken
        except ImportError as e:
            raise ImportError("BPE tokenization needs tiktoken: pip install -e '.[bpe]'") from e
        self.encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self._enc.n_vocab
        self.eot_token = self._enc.eot_token

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def to_dict(self) -> dict:
        return {"type": "tiktoken", "encoding": self.encoding_name}


def build_tokenizer(kind: str, text: str | None = None) -> Tokenizer:
    if kind == "char":
        if text is None:
            raise ValueError("A character tokenizer needs the training text to build its vocab")
        return CharTokenizer.from_text(text)
    if kind == "gpt2":
        return TiktokenTokenizer("gpt2")
    raise ValueError(f"Unknown tokenizer kind {kind!r} (expected 'char' or 'gpt2')")


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> None:
    Path(path).write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False), encoding="utf-8")


def load_tokenizer(path: str | Path) -> Tokenizer:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["type"] == "char":
        return CharTokenizer(data["chars"])
    if data["type"] == "tiktoken":
        return TiktokenTokenizer(data["encoding"])
    raise ValueError(f"Unknown tokenizer type in {path}: {data['type']!r}")
