"""Unit tests for EmbeddingManager incremental synchronization."""

import tempfile
import unittest
from pathlib import Path

from codebase_assistant.embeddings.manager import EmbeddingManager
from codebase_assistant.embeddings.mock import MockEmbeddingProvider
from codebase_assistant.ingestion.indexer import IncrementalIndexer


class TestEmbeddingManager(unittest.TestCase):
    """Test suite for EmbeddingManager."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_path = Path(self.temp_dir.name)
        self.cache_dir = self.repo_path / ".cache"

        (self.repo_path / "src").mkdir(parents=True)
        self.file1 = self.repo_path / "src" / "alpha.py"
        self.file2 = self.repo_path / "src" / "beta.py"

        self.file1.write_text("def alpha_function():\n    return 'alpha'\n", encoding="utf-8")
        self.file2.write_text("def beta_function():\n    return 'beta'\n", encoding="utf-8")

        self.indexer = IncrementalIndexer(self.repo_path, cache_dir=self.cache_dir)
        self.indexer.index()

        self.provider = MockEmbeddingProvider(dimension=64)
        self.manager = EmbeddingManager(
            repository_path=self.repo_path,
            cache_dir=self.cache_dir,
            provider=self.provider,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_initial_sync_and_incremental_no_change(self):
        # 1. Initial sync
        report1 = self.manager.sync()
        self.assertGreaterEqual(report1["total_chunks"], 2)
        self.assertEqual(report1["embedded_chunks"], report1["total_chunks"])
        self.assertEqual(report1["evicted_chunks"], 0)
        self.assertEqual(self.manager.vector_store.count(), report1["total_chunks"])

        # 2. Second sync with no changes
        report2 = self.manager.sync()
        self.assertEqual(report2["embedded_chunks"], 0)
        self.assertEqual(report2["evicted_chunks"], 0)

    def test_incremental_file_modification(self):
        # First sync
        self.manager.sync()
        initial_count = self.manager.vector_store.count()

        # Modify alpha.py
        self.file1.write_text(
            "def alpha_function_v2():\n    return 'new_alpha'\n", encoding="utf-8"
        )
        self.indexer.index()

        # Incremental sync should only re-embed alpha's new chunk
        report = self.manager.sync()
        self.assertGreaterEqual(report["embedded_chunks"], 1)
        self.assertEqual(self.manager.vector_store.count(), initial_count)

    def test_file_deletion_evicts_vectors(self):
        self.manager.sync()
        initial_count = self.manager.vector_store.count()

        # Delete beta.py and re-index
        self.file2.unlink()
        self.indexer.index()

        # Sync should evict beta's chunk
        report = self.manager.sync()
        self.assertGreater(report["evicted_chunks"], 0)
        self.assertLess(self.manager.vector_store.count(), initial_count)

    def test_rebuild_sync(self):
        self.manager.sync()
        report = self.manager.sync(rebuild=True)
        self.assertEqual(report["embedded_chunks"], report["total_chunks"])

    def test_embedding_fingerprint_mismatch_forces_rebuild(self):
        # 1. First sync with mock provider v1 (dimension 64)
        report1 = self.manager.sync()
        self.assertEqual(self.manager.vector_store.fingerprint.get("dimension"), 64)
        self.assertEqual(
            self.manager.vector_store.fingerprint.get("model_name"), "mock-embedding-v1"
        )

        # 2. Switch provider to model v2 with dimension 128
        new_provider = MockEmbeddingProvider(dimension=128, model_name="mock-embedding-v2")
        manager_v2 = EmbeddingManager(
            repository_path=self.repo_path,
            cache_dir=self.cache_dir,
            provider=new_provider,
        )

        # 3. Next sync should detect fingerprint mismatch and re-embed all chunks
        report2 = manager_v2.sync()
        self.assertEqual(report2["embedded_chunks"], report2["total_chunks"])
        self.assertEqual(manager_v2.vector_store.dimension, 128)
        self.assertEqual(manager_v2.vector_store.fingerprint.get("model_name"), "mock-embedding-v2")

    def test_empty_chunk_set_cleans_vector_store(self):
        # 1. Initial sync has vectors
        self.manager.sync()
        self.assertGreater(self.manager.vector_store.count(), 0)

        # 2. Delete all files in repository and re-index
        self.file1.unlink()
        self.file2.unlink()
        self.indexer.index()
        self.assertEqual(len(self.indexer.load_chunks()), 0)

        # 3. Synchronize with empty chunk set
        report = self.manager.sync()
        self.assertEqual(report["total_chunks"], 0)
        self.assertGreater(report["evicted_chunks"], 0)
        self.assertEqual(self.manager.vector_store.count(), 0)

        # 4. Search should return 0 results
        search_res = self.manager.vector_store.search([0.1] * 64, top_k=5)
        self.assertEqual(len(search_res), 0)

    def test_malformed_or_missing_fingerprint_forces_rebuild(self):
        # 1. Initial sync
        self.manager.sync()
        self.assertGreater(self.manager.vector_store.count(), 0)

        # 2. Corrupt/empty the fingerprint in vector store and save to disk
        self.manager.vector_store.fingerprint = {}
        self.manager.vector_store.save(self.manager.vector_store_path)

        # 3. Next sync should detect invalid fingerprint and force a full rebuild
        report = self.manager.sync()
        self.assertEqual(report["embedded_chunks"], report["total_chunks"])
        self.assertTrue(self.manager.vector_store.is_valid_fingerprint())

    def test_failed_rebuild_preserves_existing_disk_and_memory_cache(self):
        """Verify mid-rebuild embedding failure leaves existing cache intact with zero partial writes."""
        # 1. Seed valid initial index on disk and in memory
        report1 = self.manager.sync()
        self.assertGreaterEqual(report1["total_chunks"], 2)
        orig_bytes = self.manager.vector_store_path.read_bytes()
        orig_count = self.manager.vector_store.count()
        orig_fp = dict(self.manager.vector_store.fingerprint)

        # 2. Switch to incompatible v2 provider that fails on batch 2 (batch_size=1)
        call_count = {"n": 0}

        class PartialFailProvider(MockEmbeddingProvider):
            def embed_documents(self, documents, titles=None):
                call_count["n"] += 1
                if call_count["n"] >= 2:
                    raise RuntimeError("Simulated mid-rebuild API timeout")
                return super().embed_documents(documents, titles=titles)

        failing_provider = PartialFailProvider(dimension=128, model_name="mock-embedding-v2")
        mgr_v2 = EmbeddingManager(
            repository_path=self.repo_path,
            cache_dir=self.cache_dir,
            provider=failing_provider,
        )
        mgr_v2.load_vector_store()

        with self.assertRaises(RuntimeError) as ctx:
            mgr_v2.sync(batch_size=1)
        self.assertIn("Simulated mid-rebuild API timeout", str(ctx.exception))

        # On-disk cache must be byte-for-byte preserved with no partial replacement
        self.assertEqual(self.manager.vector_store_path.read_bytes(), orig_bytes)
        # In-memory store on mgr_v2 must retain original intact cache rather than partial/wiped vectors
        self.assertEqual(mgr_v2.vector_store.count(), orig_count)
        self.assertEqual(mgr_v2.vector_store.fingerprint, orig_fp)


if __name__ == "__main__":
    unittest.main()
