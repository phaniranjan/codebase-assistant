"""Gemini embedding provider using official google-genai SDK."""

import logging
import math
from typing import Any, List, Optional

from codebase_assistant.config import get_settings
from codebase_assistant.embeddings.base import BaseEmbeddingProvider

logger = logging.getLogger(__name__)

RETIRED_EMBEDDING_MODELS = {"text-embedding-004"}
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_EMBEDDING_DIMENSION = 768


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Embedding provider integrating with Google Gemini via google-genai SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self._api_key = api_key or settings.gemini_embedding_api_key or settings.gemini_api_key
        resolved_model = (
            model_name or settings.gemini_embedding_model or DEFAULT_GEMINI_EMBEDDING_MODEL
        )
        if resolved_model in RETIRED_EMBEDDING_MODELS:
            raise ValueError(
                f"Embedding model '{resolved_model}' was shut down by the Gemini API on "
                f"January 14, 2026. Update GEMINI_EMBEDDING_MODEL to '{DEFAULT_GEMINI_EMBEDDING_MODEL}'."
            )

        self._model_name = resolved_model
        resolved_dim = dimension if dimension is not None else DEFAULT_EMBEDDING_DIMENSION
        if resolved_dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {resolved_dim}.")
        self._dimension = resolved_dim

        self._client: Any = None

    def _get_client(self):
        """Lazily initialize and return the google-genai Client."""
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required to generate embeddings. "
                    "Set the GEMINI_API_KEY environment variable or pass api_key to the provider, "
                    "or use the '--provider mock' option for offline testing."
                )
            try:
                from google import genai

                self._client = genai.Client(api_key=self._api_key)
            except ImportError as e:
                raise ImportError(
                    "google-genai package is required. Install it with: pip install google-genai"
                ) from e
        return self._client

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _normalize(vec: List[float]) -> List[float]:
        """Normalize vector to unit length (L2 norm = 1.0) so dot product == cosine similarity."""
        squared_sum = sum(x * x for x in vec)
        norm = math.sqrt(squared_sum)
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]

    def _uses_embedding_2_task_format(self) -> bool:
        """Whether the configured model uses Gemini Embedding 2 task prefixes."""
        return self._model_name.startswith("gemini-embedding-2")

    def format_query(self, query: str) -> str:
        """Format retrieval query using Gemini Embedding 2 asymmetric code-retrieval prefix."""
        if self._uses_embedding_2_task_format():
            return f"task: code retrieval | query: {query}"
        return query

    def format_document(self, content: str, title: Optional[str] = None) -> str:
        """Format document text using Gemini Embedding 2 asymmetric document prefix."""
        if self._uses_embedding_2_task_format():
            doc_title = title.strip() if title and title.strip() else "none"
            return f"title: {doc_title} | text: {content}"
        return content

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding vector for a single string."""
        results = self.embed_batch([text])
        return results[0]

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector optimized for code retrieval queries."""
        return self.embed_text(self.format_query(query))

    def embed_documents(
        self, documents: List[str], titles: Optional[List[Optional[str]]] = None
    ) -> List[List[float]]:
        """Generate normalized embedding vectors formatted for repository document indexing."""
        if titles is not None and len(titles) != len(documents):
            raise ValueError(
                f"titles count ({len(titles)}) must match documents count ({len(documents)})."
            )
        formatted = [
            self.format_document(doc, title=titles[idx] if titles is not None else None)
            for idx, doc in enumerate(documents)
        ]
        return self.embed_batch(formatted)

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate separate embedding vectors for each text item in batches.

        Uses ``types.Content`` entries so ``gemini-embedding-2`` returns one embedding per
        item instead of aggregating a list of strings into a single vector.
        """
        if not texts:
            return []

        client = self._get_client()
        from google.genai import types

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            # Replace empty strings with a space to prevent API rejection
            clean_chunk = [t if t.strip() else " " for t in chunk]

            # Wrap each input in a Content object so gemini-embedding-2 produces separate embeddings
            contents: Any = [
                types.Content(parts=[types.Part.from_text(text=item)]) for item in clean_chunk
            ]

            config = None
            if self._dimension:
                config = types.EmbedContentConfig(output_dimensionality=self._dimension)

            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )

                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(clean_chunk):
                    raise RuntimeError(
                        f"Gemini embedding count mismatch for batch starting at {i}: "
                        f"expected {len(clean_chunk)}, received {len(embeddings)} from model '{self._model_name}'."
                    )

                for emb in embeddings:
                    vals = list(emb.values) if hasattr(emb, "values") else list(emb)
                    if len(vals) != self._dimension:
                        raise RuntimeError(
                            f"Gemini embedding dimension mismatch: expected {self._dimension}, got {len(vals)}."
                        )
                    all_embeddings.append(self._normalize(vals))
            except Exception as e:
                logger.error("Gemini embedding API call failed: %s", e)
                if isinstance(e, RuntimeError) and str(e).startswith("Gemini embedding "):
                    raise
                raise RuntimeError(f"Gemini embedding API error: {e}") from e

        return all_embeddings
