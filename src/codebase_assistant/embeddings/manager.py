"""Coordinates chunk embedding generation, incremental caching, and vector storage."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from codebase_assistant.config import get_settings
from codebase_assistant.embeddings.base import BaseEmbeddingProvider
from codebase_assistant.embeddings.gemini import GeminiEmbeddingProvider
from codebase_assistant.embeddings.mock import MockEmbeddingProvider
from codebase_assistant.embeddings.vector_store import VectorStore
from codebase_assistant.ingestion.indexer import IncrementalIndexer

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages embedding generation and synchronizes the local vector store with indexed chunks."""

    def __init__(
        self,
        repository_path: Path | str,
        cache_dir: Optional[Path | str] = None,
        provider: Optional[BaseEmbeddingProvider] = None,
    ) -> None:
        self.repository_path = Path(repository_path).resolve()
        settings = get_settings()

        if cache_dir:
            self.cache_dir = Path(cache_dir).resolve()
        else:
            self.cache_dir = self.repository_path / settings.cache_dir

        self.vector_store_path = self.cache_dir / "vector_index.json"
        self.indexer = IncrementalIndexer(self.repository_path, cache_dir=self.cache_dir)

        if provider is not None:
            self.provider = provider
        else:
            # Default to Gemini if API key is configured, otherwise fallback to Mock
            if settings.gemini_embedding_api_key or settings.gemini_api_key:
                try:
                    self.provider = GeminiEmbeddingProvider()
                except Exception as e:
                    logger.warning(
                        "Could not initialize GeminiEmbeddingProvider: %s. Using MockEmbeddingProvider.",
                        e,
                    )
                    self.provider = MockEmbeddingProvider()
            else:
                self.provider = MockEmbeddingProvider()

        self.vector_store = VectorStore(dimension=self.provider.dimension)

    def load_vector_store(self) -> VectorStore:
        """Load vector store from cache if present."""
        if self.vector_store_path.is_file():
            self.vector_store.load(self.vector_store_path)
        return self.vector_store

    def compute_current_fingerprint(self) -> Dict[str, Any]:
        """Compute the canonical fingerprint for the current embedding configuration."""
        fp: Dict[str, Any] = {
            "provider": self.provider.__class__.__name__,
            "model_name": self.provider.model_name,
            "dimension": self.provider.dimension,
            "normalized": True,
            "prefix_format": "File: {file_path}\nSymbol: {symbol_name}\n\n",
        }
        if str(self.provider.model_name).startswith("gemini-embedding-2"):
            fp["task_format"] = "code_retrieval_v1"
        return fp

    def sync(self, rebuild: bool = False, batch_size: int = 32) -> Dict[str, Any]:
        """Synchronize vector store with current chunks on disk incrementally.

        Only generates embeddings for newly added or modified chunks; evicts chunks
        from deleted files or older revisions.
        Enforces strict fingerprint checks across provider/model/dimension switches.
        Forces index rebuild if stored fingerprint is missing or malformed.
        Safely clears existing vector store when the repository chunk set is empty.
        """
        chunks = self.indexer.load_chunks()
        self.load_vector_store()
        current_fingerprint = self.compute_current_fingerprint()

        # 1. Handle empty chunk set: evict any existing vectors and persist clean index
        if not chunks:
            evicted_count = self.vector_store.count()
            if evicted_count > 0:
                self.vector_store.clear()
                self.vector_store.fingerprint = current_fingerprint
                self.vector_store.save(self.vector_store_path)
                logger.info(
                    "Evicted %d vectors because repository chunk set is empty.", evicted_count
                )
            return {
                "total_chunks": 0,
                "embedded_chunks": 0,
                "evicted_chunks": evicted_count,
                "dimension": self.provider.dimension,
                "model": self.provider.model_name,
            }

        # 2. Check fingerprint validity and consistency
        stored_fp = self.vector_store.fingerprint
        has_valid_fp = self.vector_store.is_valid_fingerprint()

        # If vector store has entries but fingerprint is invalid, missing, or mismatched -> force rebuild
        needs_rebuild = rebuild or (
            self.vector_store.count() > 0 and (not has_valid_fp or stored_fp != current_fingerprint)
        )

        # Build into a staging VectorStore so failed embeddings/writes never corrupt disk or in-memory cache
        if needs_rebuild:
            if self.vector_store.count() > 0:
                if not has_valid_fp:
                    logger.warning(
                        "Vector store fingerprint is missing or malformed. Rebuilding index to ensure vector consistency."
                    )
                elif stored_fp != current_fingerprint:
                    logger.warning(
                        "Embedding fingerprint mismatch (stored: %s, current: %s). Rebuilding vector store to prevent incompatible vector spaces.",
                        stored_fp,
                        current_fingerprint,
                    )
            staging_store = VectorStore(
                dimension=self.provider.dimension,
                fingerprint=dict(current_fingerprint),
            )
        else:
            staging_store = VectorStore(
                dimension=self.vector_store.dimension or self.provider.dimension,
                fingerprint=dict(current_fingerprint),
            )
            staging_store._vectors = {k: list(v) for k, v in self.vector_store._vectors.items()}
            staging_store._metadatas = {k: dict(m) for k, m in self.vector_store._metadatas.items()}

        current_chunk_ids = set(chunks.keys())
        stored_ids = set(staging_store._vectors.keys())

        # 3. Evict stale chunks
        stale_ids = list(stored_ids - current_chunk_ids)
        if stale_ids:
            staging_store.remove(stale_ids)
            logger.info("Evicted %d stale vectors from vector store.", len(stale_ids))

        # 4. Identify missing or updated chunks
        ids_to_embed: List[str] = []
        texts_to_embed: List[str] = []
        titles_to_embed: List[Optional[str]] = []
        metadatas_to_embed: List[Dict[str, Any]] = []

        for cid, chunk in chunks.items():
            stored_meta = staging_store.get_metadata(cid)
            # Re-embed if not in vector store or if content hash changed
            if stored_meta is None or stored_meta.get("content_hash") != chunk.content_hash:
                ids_to_embed.append(cid)
                # Form text to embed: prepend symbol name and file path for enhanced semantic context
                prefix = f"File: {chunk.file_path}\nSymbol: {chunk.symbol_name}\n\n"
                texts_to_embed.append(prefix + chunk.content)
                doc_title = (
                    f"{chunk.file_path} {chunk.symbol_name}"
                    if chunk.symbol_name
                    else chunk.file_path
                )
                titles_to_embed.append(doc_title)
                metadatas_to_embed.append(
                    {
                        "chunk_id": cid,
                        "file_path": chunk.file_path,
                        "symbol_name": chunk.symbol_name,
                        "chunk_type": chunk.chunk_type.value,
                        "language": chunk.language,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "content_hash": chunk.content_hash,
                    }
                )

        # 5. Generate embeddings in batches against staging store only
        if ids_to_embed:
            logger.info(
                "Generating embeddings for %d chunks using %s...",
                len(ids_to_embed),
                self.provider.model_name,
            )
            for i in range(0, len(ids_to_embed), batch_size):
                batch_ids = ids_to_embed[i : i + batch_size]
                batch_texts = texts_to_embed[i : i + batch_size]
                batch_titles = titles_to_embed[i : i + batch_size]
                batch_meta = metadatas_to_embed[i : i + batch_size]

                if hasattr(self.provider, "embed_documents"):
                    batch_vectors = self.provider.embed_documents(batch_texts, titles=batch_titles)
                else:
                    batch_vectors = self.provider.embed_batch(batch_texts)
                staging_store.add(batch_ids, batch_vectors, batch_meta)

        # 6. Atomically save replacement store, then commit in-memory reference
        staging_store.fingerprint = current_fingerprint
        staging_store.save(self.vector_store_path)
        self.vector_store = staging_store

        return {
            "total_chunks": len(chunks),
            "embedded_chunks": len(ids_to_embed),
            "evicted_chunks": len(stale_ids),
            "dimension": self.provider.dimension,
            "model": self.provider.model_name,
        }
