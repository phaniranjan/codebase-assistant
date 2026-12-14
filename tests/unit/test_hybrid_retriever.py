"""Unit tests for HybridRetriever with Reciprocal Rank Fusion."""

import unittest

from codebase_assistant.embeddings.mock import MockEmbeddingProvider
from codebase_assistant.embeddings.vector_store import VectorStore
from codebase_assistant.ingestion.models import ChunkType, CodeChunk
from codebase_assistant.retrieval.hybrid import HybridRetriever


class TestHybridRetriever(unittest.TestCase):
    """Test suite for HybridRetriever."""

    def setUp(self):
        self.chunk_a = CodeChunk(
            chunk_id="chunk_auth",
            file_path="src/auth.py",
            content="def authenticate_user(token: str):\n    return verify_jwt(token)",
            symbol_name="authenticate_user",
            language="python",
            chunk_type=ChunkType.FUNCTION,
            start_line=1,
            end_line=2,
            content_hash="h_auth",
        )
        self.chunk_b = CodeChunk(
            chunk_id="chunk_db",
            file_path="src/database.py",
            content="class DatabaseConnection:\n    def connect(self): pass",
            symbol_name="DatabaseConnection",
            language="python",
            chunk_type=ChunkType.CLASS,
            start_line=1,
            end_line=2,
            content_hash="h_db",
        )

        self.chunks = {
            self.chunk_a.chunk_id: self.chunk_a,
            self.chunk_b.chunk_id: self.chunk_b,
        }

        self.provider = MockEmbeddingProvider(dimension=128)
        self.vector_store = VectorStore(
            dimension=128,
            fingerprint={
                "provider": "MockEmbeddingProvider",
                "model_name": "mock-embedding-v1",
                "dimension": 128,
            },
        )

        # Embed and store
        vec_a = self.provider.embed_text(self.chunk_a.content)
        vec_b = self.provider.embed_text(self.chunk_b.content)
        self.vector_store.add(["chunk_auth", "chunk_db"], [vec_a, vec_b])

        self.retriever = HybridRetriever(
            chunks=self.chunks,
            vector_store=self.vector_store,
            embedding_provider=self.provider,
        )

    def test_provider_fingerprint_mismatch_raises_error(self):
        incompatible_provider = MockEmbeddingProvider(dimension=128, model_name="different-model")
        with self.assertRaises(ValueError) as ctx:
            HybridRetriever(
                chunks=self.chunks,
                vector_store=self.vector_store,
                embedding_provider=incompatible_provider,
            )
        self.assertIn("Embedding provider mismatch", str(ctx.exception))

    def test_missing_fingerprint_raises_error(self):
        legacy_store = VectorStore(dimension=128, fingerprint={})
        legacy_store.add(["chunk_auth"], [self.provider.embed_text(self.chunk_a.content)])
        with self.assertRaises(ValueError) as ctx:
            HybridRetriever(
                chunks=self.chunks,
                vector_store=legacy_store,
                embedding_provider=self.provider,
            )
        self.assertIn("missing or malformed embedding fingerprint", str(ctx.exception))

    def test_gemini_embedding_2_pipeline_and_stale_index_rebuild_integration(self):
        """Verify EmbeddingManager + GeminiEmbeddingProvider(gemini-embedding-2) + HybridRetriever RRF."""
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock

        from codebase_assistant.embeddings.gemini import GeminiEmbeddingProvider
        from codebase_assistant.embeddings.manager import EmbeddingManager
        from codebase_assistant.ingestion.indexer import IncrementalIndexer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            cache = root / "cache"
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "auth.py").write_text(
                "def verify_jwt(token: str) -> bool:\n    return token.startswith('jwt_')\n",
                encoding="utf-8",
            )
            (repo / "src" / "db.py").write_text(
                "def connect_db(uri: str) -> str:\n    return uri\n",
                encoding="utf-8",
            )

            indexer = IncrementalIndexer(repo, cache_dir=cache)
            indexer.index(rebuild=True)
            chunks = indexer.load_chunks()

            # Pre-seed an incompatible stale index built with retired text-embedding-004
            stale_store = VectorStore(
                dimension=4,
                fingerprint={
                    "provider": "GeminiEmbeddingProvider",
                    "model_name": "text-embedding-004",
                    "dimension": 4,
                },
            )
            stale_store.add([next(iter(chunks.keys()))], [[1.0, 0.0, 0.0, 0.0]])
            stale_store.save(cache / "vector_index.json")

            # Deterministic 4-d fake Gemini client scoring auth-related inputs along axis 0
            def _fake_embed(model, contents, config=None):
                embs = []
                for content_obj in contents:
                    txt = content_obj.parts[0].text.lower()
                    emb = MagicMock()
                    if "verify_jwt" in txt or "jwt" in txt or "auth" in txt:
                        emb.values = [1.0, 0.0, 0.0, 0.0]
                    else:
                        emb.values = [0.0, 1.0, 0.0, 0.0]
                    embs.append(emb)
                resp = MagicMock()
                resp.embeddings = embs
                return resp

            mock_client = MagicMock()
            mock_client.models.embed_content.side_effect = _fake_embed

            gemini_provider = GeminiEmbeddingProvider(
                api_key="test-key", model_name="gemini-embedding-2", dimension=4
            )
            gemini_provider._client = mock_client

            manager = EmbeddingManager(repo, cache_dir=cache, provider=gemini_provider)
            sync_report = manager.sync()
            self.assertEqual(sync_report["model"], "gemini-embedding-2")
            self.assertEqual(sync_report["embedded_chunks"], len(chunks))
            self.assertEqual(
                manager.vector_store.fingerprint.get("task_format"), "code_retrieval_v1"
            )

            retriever = HybridRetriever(
                chunks=chunks,
                vector_store=manager.load_vector_store(),
                embedding_provider=gemini_provider,
            )
            results = retriever.search("verify_jwt auth token", top_k=2, mode="hybrid")
            self.assertGreaterEqual(len(results), 1)
            self.assertEqual(results[0].chunk.file_path, "src/auth.py")

    def test_hybrid_search_rrf(self):
        results = self.retriever.search("authenticate user token", top_k=2, mode="hybrid")
        self.assertEqual(len(results), 2)
        # Auth chunk should rank top
        self.assertEqual(results[0].chunk_id, "chunk_auth")
        self.assertIsNotNone(results[0].dense_rank)
        self.assertIsNotNone(results[0].sparse_rank)
        self.assertGreater(results[0].score, results[1].score)

    def test_dense_only_search(self):
        results = self.retriever.search("database connection", top_k=1, mode="dense_only")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk_db")
        self.assertIsNotNone(results[0].dense_score)
        self.assertIsNone(results[0].sparse_score)

    def test_sparse_only_search(self):
        results = self.retriever.search("verify_jwt", top_k=1, mode="sparse_only")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk_auth")
        self.assertIsNotNone(results[0].sparse_score)
        self.assertIsNone(results[0].dense_score)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            self.retriever.search("query", mode="unknown_mode")


if __name__ == "__main__":
    unittest.main()
