"""Embedding seam for nmem-sym.

One place to obtain an embedding provider. Prefers nmem core's canonical
``EmbeddingProvider`` (shared model, config-driven, swappable backends);
falls back to a local sentence-transformers adapter so standalone nmem-sym
(nmem not installed) keeps working.

Every embedder consumer in nmem-sym uses the provider contract:
``embed(text) -> list[float]``, ``embed_batch(texts) -> list[list[float]]``,
and a ``dimensions`` property. See
docs/proposals/nmem-sym-embedding-seam-unification.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from nmem_sym import config

if TYPE_CHECKING:  # pragma: no cover — typing only; nmem may be absent at runtime
    from nmem.providers.embedding.base import EmbeddingProvider


class LocalEmbedder:
    """Minimal EmbeddingProvider for standalone nmem-sym (nmem not installed).

    Mirrors nmem's SentenceTransformersProvider surface — embed / embed_batch /
    dimensions — with normalize_embeddings=True so both build paths are
    byte-consistent. Normalization is cosine-invariant (all symbol_* indexes are
    vector_cosine_ops), so it changes no rankings; see the proposal doc."""

    def __init__(self, model: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model, device=device)
        self._dim = self._model.get_sentence_embedding_dimension()

    @property
    def dimensions(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._model.encode(
            texts, normalize_embeddings=True, batch_size=32
        ).tolist()


def default_embedder(model_name: str | None = None) -> "EmbeddingProvider":
    """Build an embedding provider for a standalone entrypoint (no SymbolGraph in
    hand — e.g. run_extraction, the activation CLI, proposal replay). Prefers
    nmem core's canonical provider; falls back to LocalEmbedder.

    The full ``model_name`` is passed through unchanged — SentenceTransformer
    resolves the ``sentence-transformers/`` shorthand natively, and preserving
    the identifier keeps other HF namespaces (e.g. ``BAAI/…``) and local model
    paths working."""
    model = model_name or config.settings.embed_model
    try:
        from nmem.providers.embedding.sentence_transformers_provider import (
            SentenceTransformersProvider,
        )
        return SentenceTransformersProvider(model=model)
    except ImportError:
        return LocalEmbedder(model)
