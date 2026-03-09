"""Deterministic vocabulary definition and token-ID conversion utilities."""

from __future__ import annotations

from dataclasses import dataclass


BUILTIN_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<UNK>",
    "the",
    "a",
    "an",
    "this",
    "that",
    "is",
    "are",
    "was",
    "were",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "and",
    "or",
    "but",
    "not",
    "with",
    "without",
    "from",
    "by",
    "as",
    "it",
    "you",
    "we",
    "they",
    "i",
    "he",
    "she",
    "them",
    "our",
    "your",
    "their",
    "text",
    "token",
    "tokens",
    "model",
    "transformer",
    "attention",
    "embedding",
    "vector",
    "matrix",
    "position",
    "input",
    "output",
    "next",
    "probability",
    "debug",
    "visualize",
    "learn",
    "generate",
    "hello",
    "world",
    "example",
    "simple",
    "test",
    ".",
    ",",
    "!",
    "?",
)


@dataclass(frozen=True)
class Vocabulary:
    """Deterministic vocabulary with unknown-token fallback support."""

    tokens: tuple[str, ...] = BUILTIN_TOKENS
    unk_token: str = "<UNK>"

    def __post_init__(self) -> None:
        if self.unk_token not in self.tokens:
            raise ValueError(f"Unknown token marker {self.unk_token!r} is missing from vocabulary tokens.")

    @property
    def size(self) -> int:
        """Return the vocabulary size."""

        return len(self.tokens)

    @property
    def token_to_id(self) -> dict[str, int]:
        """Return token-to-id mapping built in token order."""

        return {token: index for index, token in enumerate(self.tokens)}

    @property
    def id_to_token(self) -> dict[int, str]:
        """Return id-to-token mapping built in token order."""

        return {index: token for index, token in enumerate(self.tokens)}

    @property
    def unk_id(self) -> int:
        """Return the ID of the unknown-token marker."""

        return self.token_to_id[self.unk_token]

    def lookup_id(self, token: str) -> int:
        """Map a token to its ID, using unknown fallback when needed."""

        return self.token_to_id.get(token, self.unk_id)

    def lookup_token(self, token_id: int) -> str:
        """Map an ID back to a token, returning unknown token if out of range."""

        return self.id_to_token.get(token_id, self.unk_token)

    def encode(self, tokens: list[str]) -> list[int]:
        """Encode a token list into IDs."""

        return [self.lookup_id(token) for token in tokens]

    def decode(self, token_ids: list[int]) -> list[str]:
        """Decode token IDs back into token strings."""

        return [self.lookup_token(token_id) for token_id in token_ids]
