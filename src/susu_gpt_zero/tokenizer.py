"""Deterministic character tokenizer for the from-scratch baseline."""
from __future__ import annotations

class CharTokenizer:
    def __init__(self, vocabulary: list[str]) -> None:
        if not vocabulary or len(set(vocabulary)) != len(vocabulary):
            raise ValueError("vocabulary must be non-empty and contain unique characters")
        self.vocabulary = vocabulary
        self.stoi = {char: index for index, char in enumerate(vocabulary)}
        self.itos = {index: char for char, index in self.stoi.items()}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"text contains characters outside vocabulary: {unknown[:8]!r}")
        return [self.stoi[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        try:
            return "".join(self.itos[index] for index in token_ids)
        except KeyError as exc:
            raise ValueError(f"unknown token id: {exc.args[0]}") from exc

    def to_dict(self) -> dict:
        return {"type": "character", "vocabulary": self.vocabulary}

    @classmethod
    def from_dict(cls, payload: dict) -> "CharTokenizer":
        if payload.get("type") != "character":
            raise ValueError("unsupported tokenizer type")
        return cls(payload["vocabulary"])
