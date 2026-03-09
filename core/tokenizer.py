"""Simple whitespace tokenizer for deterministic educational preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

from core.vocabulary import Vocabulary


@dataclass(frozen=True)
class WhitespaceTokenizer:
    """Whitespace tokenizer with vocabulary-based ID conversion."""

    vocabulary: Vocabulary
    lowercase: bool = True

    def tokenize(self, text: str) -> list[str]:
        """Split text by whitespace and normalize casing if configured."""

        normalized = text.strip()
        if self.lowercase:
            normalized = normalized.lower()

        if not normalized:
            return []
        return normalized.split()

    def tokens_to_ids(self, tokens: list[str]) -> list[int]:
        """Convert tokens into vocabulary IDs."""

        return self.vocabulary.encode(tokens)

    def text_to_ids(self, text: str) -> list[int]:
        """Tokenize text and convert directly to token IDs."""

        tokens = self.tokenize(text)
        return self.tokens_to_ids(tokens)
