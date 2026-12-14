"""Deterministic tokenizers for the from-scratch baseline."""
from __future__ import annotations

from collections import Counter
import unicodedata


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


class ChineseTokenizer:
    """Small corpus-trained greedy tokenizer with CJK character fallback.

    Frequent adjacent CJK pairs/triples become compact tokens. All original
    characters remain in the vocabulary, so encoding never drops text.
    This is an experimental tokenizer, not SentencePiece/BPE.
    """
    UNK = "<unk>"

    def __init__(self, vocabulary: list[str], max_piece_length: int = 3) -> None:
        if not vocabulary or len(set(vocabulary)) != len(vocabulary):
            raise ValueError("vocabulary must be non-empty and unique")
        self.vocabulary = vocabulary
        self.stoi = {piece: index for index, piece in enumerate(vocabulary)}
        self.itos = {index: piece for piece, index in self.stoi.items()}
        self.max_piece_length = max_piece_length

    @staticmethod
    def _is_cjk(char: str) -> bool:
        code = ord(char)
        return (
            0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x2FA1F
        )

    @classmethod
    def from_text(cls, text: str, min_pair_frequency: int = 2) -> "ChineseTokenizer":
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        counts: Counter[str] = Counter()
        for index, char in enumerate(text):
            if not cls._is_cjk(char):
                continue
            for size in (2, 3):
                piece = text[index:index + size]
                if len(piece) == size and all(cls._is_cjk(item) for item in piece):
                    counts[piece] += 1
        characters = sorted(set(text))
        frequent = sorted(
            (piece for piece, count in counts.items() if count >= min_pair_frequency),
            key=lambda item: (-len(item), item),
        )
        vocabulary = [cls.UNK] + characters + [piece for piece in frequent if piece not in set(characters)]
        return cls(vocabulary)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            match = None
            if self._is_cjk(text[index]):
                for size in range(self.max_piece_length, 1, -1):
                    candidate = text[index:index + size]
                    if len(candidate) == size and candidate in self.stoi:
                        match = candidate
                        break
            if match is None:
                match = text[index] if text[index] in self.stoi else self.UNK
            ids.append(self.stoi[match])
            index += len(match) if match != self.UNK else 1
        return ids

    def decode(self, token_ids: list[int]) -> str:
        try:
            return "".join(self.itos[index] for index in token_ids).replace(self.UNK, "�")
        except KeyError as exc:
            raise ValueError(f"unknown token id: {exc.args[0]}") from exc

    def to_dict(self) -> dict:
        return {
            "type": "chinese_greedy_v1",
            "vocabulary": self.vocabulary,
            "max_piece_length": self.max_piece_length,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ChineseTokenizer":
        if payload.get("type") != "chinese_greedy_v1":
            raise ValueError("unsupported tokenizer type")
        return cls(payload["vocabulary"], payload.get("max_piece_length", 3))


def tokenizer_from_dict(payload: dict):
    kind = payload.get("type")
    if kind == "character":
        return CharTokenizer.from_dict(payload)
    if kind == "chinese_greedy_v1":
        return ChineseTokenizer.from_dict(payload)
    raise ValueError(f"unsupported tokenizer type: {kind!r}")
