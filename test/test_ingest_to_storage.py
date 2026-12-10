import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine

from rag.core.schemas.chunking_schemas import Chunking_Document
from rag.core.schemas.cleaning_schemas import Cleaned_Document
from rag.core.schemas.embedding_schemas import Embedding_Document
from rag.core.schemas.ingestion_schemas import DocumentMetadata, ParsedDocument
from rag.document_store.document.models import Base
from rag.document_store.document.repository import PostgresDocumentRepository
from rag.document_store.document.service import DocumentVersionService, UpdateResult
from scripts import ingest_to_storage
from scripts.ingest_to_storage import (
    DEFAULT_CORPUS_MANIFEST,
    DailyRateLimitError,
    _clean_document_content,
    _GraphSyncCheckpoint,
    _PacingState,
    _parse_retry_after_seconds,
    _RateLimitRetryingGenerator,
    collect_sources,
    is_expired_policy_status,
    load_manifest_entries,
    load_manifest_merchants,
    process_document_content,
    resolve_ingestion_plan,
    resolve_manifest_path,
    slice_ingestion_plan,
    stable_directory_doc_id,
)


class FakeIngestion:
    def run(self, source: str) -> ParsedDocument:
        self.source = Path(source)
        self.content = self.source.read_bytes()
        return ParsedDocument(
            metadata=DocumentMetadata(doc_id="", source=str(self.source), file_type="md")
        )


class FakeCleaner:
    def run(self, parsed: ParsedDocument) -> Cleaned_Document:
        self.parsed = parsed
        return Cleaned_Document(metadata=parsed.metadata, blocks=parsed.blocks)


class FakeChunker:
    def run(self, cleaned: Cleaned_Document) -> Chunking_Document:
        self.cleaned = cleaned
        return Chunking_Document(metadata=cleaned.metadata)


class FakeEmbedder:
    def run(self, chunked: Chunking_Document) -> Embedding_Document:
        return Embedding_Document(metadata=chunked.metadata)


class FakeClassifier:
    def __init__(self, events):
        self.documents = []
        self.events = events

    def run(self, cleaned: Cleaned_Document) -> Cleaned_Document:
        self.documents.append(cleaned)
        self.events.append("classified")
        return cleaned


class TestIngestToStorage(unittest.TestCase):
    def test_cleans_unchanged_content_for_graph_processing(self):
        ingestion = FakeIngestion()
        cleaner = FakeCleaner()

        cleaned = _clean_document_content(
            b"return and refund policy",
            "doc_42",
            source_name="policy.md",
            file_suffix=".md",
            ingestion=ingestion,
            cleaner=cleaner,
        )

        self.assertEqual(ingestion.content, b"return and refund policy")
        self.assertEqual(cleaned.metadata.doc_id, "doc_42")
        self.assertEqual(cleaned.metadata.source, "policy.md")
        self.assertFalse(ingestion.source.exists())

    def test_collects_supported_files_recursively_and_skips_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "return_refund"
            nested = root / "archive"
            nested.mkdir(parents=True)
            first = root / "policy.md"
            second = nested / "policy.pdf"
            first.write_text("# Policy", encoding="utf-8")
            second.write_bytes(b"%PDF")
            (root / "manifest.json").write_text("[]", encoding="utf-8")
            (root / "notes.txt").write_text("not an ingestion source", encoding="utf-8")

            sources = collect_sources(root, (".md", ".pdf"))

            expected = sorted(
                [first.resolve(), second.resolve()],
                key=lambda path: path.relative_to(root.resolve()).as_posix().casefold(),
            )
            self.assertEqual(sources, expected)

    def test_directory_doc_id_is_stable_and_distinguishes_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "return_refund"
            first = root / "one" / "policy.md"
            second = root / "two" / "policy.md"
            first.parent.mkdir(parents=True)
            second.parent.mkdir()
            first.touch()
            second.touch()

            first_id = stable_directory_doc_id(first, root, "shopviet_default")

            self.assertEqual(first_id, stable_directory_doc_id(first, root, "shopviet_default"))
            self.assertNotEqual(first_id, stable_directory_doc_id(second, root, "shopviet_default"))
            self.assertNotEqual(first_id, stable_directory_doc_id(first, root, "techzone_vn"))
            self.assertRegex(first_id, r"^batch_[0-9a-f]{32}$")

    def test_manifest_auto_detection_and_per_file_merchant_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "return_refund1"
            root.mkdir()
            first = root / "01_general.pdf"
            second = root / "21_merchant_techzone_dien_tu.pdf"
            first.write_bytes(b"%PDF")
            second.write_bytes(b"%PDF")
            manifest = root / DEFAULT_CORPUS_MANIFEST
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "file": "21_merchant_techzone_dien_tu.pdf",
                            "merchant_id": "techzone_vn",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            sources = collect_sources(root, (".pdf",))
            detected = resolve_manifest_path(root)
            self.assertEqual(detected, manifest)
            self.assertIsNone(resolve_manifest_path(root, ignore_manifest=True))
            with self.assertRaises(ValueError):
                resolve_manifest_path(root, manifest=manifest, ignore_manifest=True)

            merchants = load_manifest_merchants(manifest)
            plan = resolve_ingestion_plan(
                root,
                sources,
                default_merchant_id="shopviet_default",
                manifest_merchants=merchants,
            )
            self.assertEqual(
                plan,
                [
                    (first.resolve(), "shopviet_default"),
                    (second.resolve(), "techzone_vn"),
                ],
            )
            with self.assertRaises(ValueError):
                resolve_ingestion_plan(root, sources, manifest_merchants=merchants)

    def test_load_manifest_rejects_conflicting_duplicate_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {"file": "a.pdf", "merchant_id": "merchant_a"},
                        {"file": "a.pdf", "merchant_id": "merchant_b"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_manifest_merchants(manifest)

    def test_main_skip_graph_uses_manifest_merchants_and_skips_graph_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "corpus"
            root.mkdir()
            first = root / "01_general.pdf"
            second = root / "21_techzone.pdf"
            first.write_bytes(b"%PDF-1")
            second.write_bytes(b"%PDF-2")
            (root / DEFAULT_CORPUS_MANIFEST).write_text(
                json.dumps([{"file": "21_techzone.pdf", "merchant_id": "techzone_vn"}]),
                encoding="utf-8",
            )

            recorded_updates: list[tuple[str, str]] = []

            class FakeVersionService:
                def __init__(self, *args, **kwargs):
                    pass

                def update(self, *, merchant_id, doc_id, source_name, **kwargs):
                    recorded_updates.append((source_name, merchant_id))
                    return UpdateResult(doc_id=doc_id, version_number=1, status="READY")

            fake_settings = MagicMock()
            fake_settings.allowed_file_extensions = (".pdf",)
            fake_settings.storage_settings.postgres_url_value = "postgresql+psycopg://rag:rag@localhost:5432/rag"
            fake_settings.storage_settings.published_versions_manifest = str(Path(directory) / "published.json")

            def fake_validator_run(path_str: str):
                validated = MagicMock()
                validated.local_path = Path(path_str)
                validated.file_type = "pdf"
                return validated

            fake_validator_instance = MagicMock()
            fake_validator_instance.run.side_effect = fake_validator_run

            with (
                patch.object(ingest_to_storage, "configure_logging"),
                patch.object(ingest_to_storage, "get_settings", return_value=fake_settings),
                patch.object(ingest_to_storage, "PostgresDocumentRepository") as mock_repo,
                patch.object(ingest_to_storage, "QdrantDB"),
                patch.object(ingest_to_storage, "create_elasticsearch_keyword_index"),
                patch.object(ingest_to_storage, "IngestionPipeline"),
                patch.object(ingest_to_storage, "DocumentCleaner"),
                patch.object(ingest_to_storage, "Sentence_transformer"),
                patch.object(ingest_to_storage, "GraphRagPipeline") as mock_graph,
                patch.object(ingest_to_storage, "DocumentVersionService", FakeVersionService),
                patch.object(ingest_to_storage, "SourceValidator", return_value=fake_validator_instance),
            ):
                exit_code = ingest_to_storage.main(
                    [str(root), "--merchant-id", "shopviet_default", "--skip-graph"]
                )

            self.assertEqual(exit_code, 0)
            mock_graph.from_settings.assert_not_called()
            mock_repo.return_value.create_schema.assert_called_once()
            self.assertEqual(
                recorded_updates,
                [
                    ("01_general.pdf", "shopviet_default"),
                    ("21_techzone.pdf", "techzone_vn"),
                ],
            )

    def test_parse_retry_after_seconds_from_header_and_groq_messages(self) -> None:
        class FakeError(Exception):
            def __init__(self, msg: str, headers: dict[str, str] | None = None):
                super().__init__(msg)
                self.response = MagicMock(headers=headers) if headers is not None else None

        self.assertEqual(_parse_retry_after_seconds(FakeError("429", {"retry-after": "18"})), 18.0)
        self.assertAlmostEqual(
            _parse_retry_after_seconds(FakeError("Rate limit reached. Please try again in 14.32s.")),
            14.32,
        )
        self.assertAlmostEqual(
            _parse_retry_after_seconds(FakeError("Please try again in 1m23.5s.")),
            83.5,
        )
        self.assertAlmostEqual(
            _parse_retry_after_seconds(FakeError("Please try again in 500ms.")),
            0.5,
        )
        self.assertIsNone(_parse_retry_after_seconds(FakeError("unrelated error")))

    def test_retrying_generator_paces_shared_state_and_respects_retry_after(self) -> None:
        now = [100.0]
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        class FlakyGenerator:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
                self.calls += 1
                if self.calls == 2:
                    err = RuntimeError("Error code: 429 - rate_limit_exceeded. Please try again in 12s.")
                    err.status_code = 429  # type: ignore[attr-defined]
                    raise err
                return f"ok:{prompt}"

        pacing = _PacingState()
        inner = FlakyGenerator()
        gen_a = _RateLimitRetryingGenerator(
            inner,
            min_interval_seconds=3.0,
            max_retry_wait_seconds=120.0,
            pacing_state=pacing,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )
        gen_b = _RateLimitRetryingGenerator(
            inner,
            min_interval_seconds=3.0,
            max_retry_wait_seconds=120.0,
            pacing_state=pacing,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )

        self.assertEqual(gen_a.generate("first", max_tokens=100, timeout_seconds=5), "ok:first")
        now[0] += 1.0  # Only 1s elapsed; should pace 2s before next call.
        self.assertEqual(gen_b.generate("second", max_tokens=100, timeout_seconds=5), "ok:second")
        # Call 2 paced 2.0s, hit 429 asking 12s -> waited 13.0s (12 + 1s buffer), then succeeded.
        self.assertEqual(sleeps, [2.0, 13.0])

    def test_retrying_generator_aborts_immediately_on_daily_or_long_limit(self) -> None:
        sleeps: list[float] = []

        class DailyLimitGen:
            def __init__(self, message: str) -> None:
                self.message = message

            def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
                err = RuntimeError(self.message)
                err.status_code = 429  # type: ignore[attr-defined]
                raise err

        daily = _RateLimitRetryingGenerator(
            DailyLimitGen("Rate limit reached: tokens per day (TPD) exceeded. Please try again in 21m."),
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(DailyRateLimitError):
            daily.generate("prompt", max_tokens=100, timeout_seconds=5)
        self.assertEqual(sleeps, [])

        long_wait = _RateLimitRetryingGenerator(
            DailyLimitGen("rate_limit_exceeded. Please try again in 3m30s."),
            max_retry_wait_seconds=120.0,
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(DailyRateLimitError):
            long_wait.generate("prompt", max_tokens=100, timeout_seconds=5)
        self.assertEqual(sleeps, [])

    def test_slice_ingestion_plan_bounds_and_global_indexes(self) -> None:
        plan = [(Path(f"doc_{idx}.pdf"), "m1") for idx in range(1, 6)]
        self.assertEqual(
            slice_ingestion_plan(plan, start=2, limit=2),
            [(2, Path("doc_2.pdf"), "m1"), (3, Path("doc_3.pdf"), "m1")],
        )
        with self.assertRaises(ValueError):
            slice_ingestion_plan(plan, start=0)
        with self.assertRaises(ValueError):
            slice_ingestion_plan(plan, start=1, limit=0)
        with self.assertRaises(ValueError):
            slice_ingestion_plan(plan, start=6)

    def test_graph_sync_checkpoint_verifies_db_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "graph_synced_versions.json"
            checkpoint = _GraphSyncCheckpoint(checkpoint_path)
            checkpoint.mark_synced(
                "doc_1",
                version_number=1,
                merchant_id="shopviet_default",
                persisted_chunks=4,
                eligible_blocks=4,
            )
            checkpoint.mark_synced(
                "doc_empty",
                version_number=1,
                merchant_id="shopviet_default",
                persisted_chunks=0,
                eligible_blocks=0,
            )

            reloaded = _GraphSyncCheckpoint(checkpoint_path)
            postgres_with_rows = MagicMock()
            postgres_with_rows.has_synced_chunks.side_effect = lambda doc_id, version: (
                doc_id,
                version,
            ) in {("doc_1", 1), ("doc_missing_from_json", 1)}
            postgres_wiped = MagicMock()
            postgres_wiped.has_synced_chunks.return_value = False

            self.assertTrue(reloaded.is_synced("doc_1", 1, postgres=postgres_with_rows))
            self.assertFalse(reloaded.is_synced("doc_1", 1, postgres=postgres_wiped))
            self.assertTrue(reloaded.is_synced("doc_missing_from_json", 1, postgres=postgres_with_rows))
            self.assertFalse(reloaded.is_synced("doc_1", 2, postgres=postgres_with_rows))
            self.assertTrue(reloaded.is_synced("doc_empty", 1, postgres=postgres_wiped))

    def test_document_version_service_recovers_after_failed_version_without_unique_collision(self) -> None:
        from sqlalchemy import create_engine

        from rag.document_store.document.models import Base
        from rag.document_store.document.repository import PostgresDocumentRepository
        from rag.document_store.document.service import DocumentVersionService

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        repo = PostgresDocumentRepository("sqlite:///:memory:", engine=engine)
        with tempfile.TemporaryDirectory() as directory:
            service = DocumentVersionService(
                repo,
                manifest_path=Path(directory) / "published_versions.json",
            )
            with self.assertRaisesRegex(RuntimeError, "transient failure"):
                service.update(
                    merchant_id="shopviet_default",
                    doc_id="batch_failed_doc",
                    content=b"policy bytes",
                    source_name="15_thiet_bi_y_te_va_tpcn.pdf",
                    storage_key="15.pdf",
                    file_type="pdf",
                    process=lambda *_: (_ for _ in ()).throw(RuntimeError("transient failure")),
                )

            result = service.update(
                merchant_id="shopviet_default",
                doc_id="batch_failed_doc",
                content=b"policy bytes",
                source_name="15_thiet_bi_y_te_va_tpcn.pdf",
                storage_key="15.pdf",
                file_type="pdf",
                process=lambda _content, assigned_id: Embedding_Document(
                    metadata=DocumentMetadata(
                        doc_id=assigned_id,
                        source="15_thiet_bi_y_te_va_tpcn.pdf",
                        file_type="pdf",
                        merchant_id="shopviet_default",
                    )
                ),
            )

        self.assertEqual(result.version_number, 2)
        self.assertEqual(result.status, "READY")
        current = repo.get_current_version("batch_failed_doc")
        self.assertIsNotNone(current)
        self.assertEqual(current.version_number, 2)
        engine.dispose()

    def test_retrying_generator_raises_daily_limit_when_retries_exhausted(self) -> None:
        sleeps: list[float] = []

        class Always429:
            def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
                err = RuntimeError("Error code: 429 - rate_limit_exceeded")
                err.status_code = 429  # type: ignore[attr-defined]
                raise err

        retrying = _RateLimitRetryingGenerator(
            Always429(),
            min_interval_seconds=0.0,
            max_retry_wait_seconds=120.0,
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(DailyRateLimitError):
            retrying.generate("prompt", max_tokens=100, timeout_seconds=5)
        self.assertEqual(len(sleeps), len(_RateLimitRetryingGenerator._RETRY_DELAYS_SECONDS))

    def test_postgres_graph_repo_has_synced_chunks(self) -> None:
        from sqlalchemy import create_engine

        from rag.core.schemas.graphrag_schemas import (
            ExtractionResult,
            GraphChunk,
            GraphSyncPayload,
        )
        from rag.document_store.graph_store.repository import (
            PostgresGraphChunkRepository,
        )

        repo = PostgresGraphChunkRepository("sqlite:///:memory:", engine=create_engine("sqlite:///:memory:"))
        repo.create_schema()

        self.assertFalse(repo.has_synced_chunks("doc_1", 1))
        for cid in ("c1", "c2"):
            repo.enqueue(
                GraphSyncPayload(
                    chunk=GraphChunk(
                        id=cid,
                        chunk_id=cid,
                        doc_id="doc_1",
                        merchant_id="shopviet_default",
                        version_number=1,
                        raw_text="policy text",
                    ),
                    extraction=ExtractionResult(chunk_id=cid),
                )
            )
        self.assertFalse(repo.has_synced_chunks("doc_1", 1))
        repo.mark_synced("c1")
        self.assertFalse(repo.has_synced_chunks("doc_1", 1))
        repo.mark_synced("c2")
        self.assertTrue(repo.has_synced_chunks("doc_1", 1))
        self.assertFalse(repo.has_synced_chunks("doc_1", 2))

    def test_main_skips_synced_graph_docs_and_stops_cleanly_on_daily_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "corpus"
            root.mkdir()
            for name in ("01_a.pdf", "02_b.pdf", "03_c.pdf"):
                (root / name).write_bytes(f"%PDF-{name}".encode())

            published_manifest = Path(directory) / "published_versions.json"
            doc1_id = stable_directory_doc_id(root / "01_a.pdf", root, "shopviet_default")
            _GraphSyncCheckpoint(published_manifest.with_name("graph_synced_versions.json")).mark_synced(
                doc1_id,
                version_number=1,
                merchant_id="shopviet_default",
                persisted_chunks=2,
                eligible_blocks=2,
            )

            class NoOpVersionService:
                def __init__(self, *args, **kwargs):
                    pass

                def update(self, *, doc_id, **kwargs):
                    return UpdateResult(doc_id=doc_id, version_number=1, status="READY", no_op=True)

            fake_settings = MagicMock()
            fake_settings.allowed_file_extensions = (".pdf",)
            fake_settings.storage_settings.postgres_url_value = "postgresql+psycopg://rag:rag@localhost:5432/rag"
            fake_settings.storage_settings.published_versions_manifest = str(published_manifest)

            fake_graph = MagicMock()
            fake_graph.extractor.max_tokens = 2048
            fake_graph.postgres.has_synced_chunks.side_effect = (
                lambda doc_id, version: (doc_id, version) == (doc1_id, 1)
            )
            fake_graph.run.side_effect = DailyRateLimitError("TPD reached")

            def fake_validator_run(path_str: str):
                validated = MagicMock()
                validated.local_path = Path(path_str)
                validated.file_type = "pdf"
                return validated

            fake_validator_instance = MagicMock()
            fake_validator_instance.run.side_effect = fake_validator_run

            cleaned_calls: list[str] = []

            def fake_clean(content, doc_id, *, source_name, **kwargs):
                cleaned_calls.append(source_name)
                return Cleaned_Document(
                    metadata=DocumentMetadata(
                        doc_id=doc_id,
                        source=source_name,
                        file_type="pdf",
                        merchant_id="shopviet_default",
                    )
                )

            with (
                patch.object(ingest_to_storage, "configure_logging"),
                patch.object(ingest_to_storage, "get_settings", return_value=fake_settings),
                patch.object(ingest_to_storage, "PostgresDocumentRepository"),
                patch.object(ingest_to_storage, "QdrantDB"),
                patch.object(ingest_to_storage, "create_elasticsearch_keyword_index"),
                patch.object(ingest_to_storage, "IngestionPipeline"),
                patch.object(ingest_to_storage, "DocumentCleaner"),
                patch.object(ingest_to_storage, "Sentence_transformer"),
                patch.object(ingest_to_storage.GraphRagPipeline, "from_settings", return_value=fake_graph),
                patch.object(ingest_to_storage, "DocumentVersionService", NoOpVersionService),
                patch.object(ingest_to_storage, "SourceValidator", return_value=fake_validator_instance),
                patch.object(ingest_to_storage, "_clean_document_content", side_effect=fake_clean),
            ):
                exit_code = ingest_to_storage.main(
                    [
                        str(root),
                        "--merchant-id",
                        "shopviet_default",
                        "--graph-delay",
                        "0",
                        "--graph-doc-delay",
                        "0",
                    ]
                )

            self.assertEqual(exit_code, 1)
            # 01_a.pdf skipped (already synced); 02_b.pdf hit DailyRateLimitError; 03_c.pdf was NOT attempted.
            self.assertEqual(cleaned_calls, ["02_b.pdf"])
            self.assertEqual(fake_graph.run.call_count, 1)

    def test_processes_content_and_preserves_database_identity(self) -> None:
        ingestion = FakeIngestion()
        cleaner = FakeCleaner()
        chunker = FakeChunker()
        embedder = FakeEmbedder()

        result = process_document_content(
            b"return and refund policy",
            "doc_42",
            source_name="policy.md",
            file_suffix=".md",
            ingestion=ingestion,
            cleaner=cleaner,
            chunker=chunker,
            embedder=embedder,
        )

        self.assertEqual(ingestion.content, b"return and refund policy")
        self.assertIsNotNone(result.metadata)
        if result.metadata is None:
            self.fail("Embedding document lost its metadata")
        self.assertEqual(result.metadata.doc_id, "doc_42")
        self.assertEqual(result.metadata.source, "policy.md")
        self.assertFalse(ingestion.source.exists())

    def test_chunks_document_before_classification_and_passes_chunked_to_graph_stage(self):
        ingestion = FakeIngestion()
        cleaner = FakeCleaner()
        events = []
        classifier = FakeClassifier(events)

        class RecordingChunker(FakeChunker):
            def run(self, cleaned: Cleaned_Document) -> Chunking_Document:
                events.append("chunked")
                self.chunked = super().run(cleaned)
                return self.chunked

        chunker = RecordingChunker()
        embedder = FakeEmbedder()
        chunked_documents = []

        process_document_content(
            b"return and refund policy",
            "doc_42",
            source_name="policy.md",
            file_suffix=".md",
            ingestion=ingestion,
            cleaner=cleaner,
            chunker=chunker,
            embedder=embedder,
            classifier=classifier,
            on_chunked=chunked_documents.append,
        )

        self.assertEqual(classifier.documents, [chunker.chunked])
        self.assertEqual(chunked_documents, [chunker.chunked])
        self.assertEqual(events, ["chunked", "classified"])

    def test_loads_chunked_document_from_vector_store_preserving_chunk_ids(self):
        from rag.core.schemas.search_schemas import SearchHit

        class FakeVectorStore:
            def get_doc_chunks(self, doc_id, *, version, chunk_indices=None, merchant_id):
                self.args = (doc_id, version, chunk_indices, merchant_id)
                return [
                    SearchHit(
                        doc_id=doc_id,
                        version=version,
                        chunk_id="qdrant-chunk-uuid-0",
                        chunk_index=0,
                        text="Contextual text 0",
                        score=0.0,
                        metadata={
                            "raw_text": "Raw text 0",
                            "contextualized_text": "Contextual text 0",
                            "hierarchical_path": "Muc 1 > Dieu kien",
                            "top_heading": "Muc 1",
                            "section": "Dieu kien",
                            "subsection": ["Chi tiet"],
                            "topic": ["return"],
                            "policy_code": "POL-01",
                            "doc_title": "Chinh sach hoan tra",
                        },
                    ),
                    SearchHit(
                        doc_id=doc_id,
                        version=version,
                        chunk_id="qdrant-chunk-uuid-1",
                        chunk_index=1,
                        text="Contextual text 1",
                        score=0.0,
                        metadata={
                            "raw_text": "Raw text 1",
                            "contextualized_text": "Contextual text 1",
                            "hierarchical_path": "Muc 2",
                        },
                    ),
                ]

        store = FakeVectorStore()
        chunked = ingest_to_storage._load_chunked_document_from_vector_store(
            store,
            doc_id="doc_42",
            version_number=2,
            merchant_id="shopviet_default",
            source_name="policy.pdf",
            file_type="pdf",
        )

        self.assertIsNotNone(chunked)
        assert chunked is not None
        self.assertEqual(store.args, ("doc_42", 2, None, "shopviet_default"))
        self.assertEqual([b.block_id for b in chunked.blocks], ["qdrant-chunk-uuid-0", "qdrant-chunk-uuid-1"])
        self.assertEqual(chunked.blocks[0].raw_text, "Raw text 0")
        self.assertEqual(chunked.blocks[0].contextual_text, "Contextual text 0")
        self.assertEqual(chunked.blocks[0].hierarchical_path, "Muc 1 > Dieu kien")
        self.assertEqual(chunked.metadata.policy_code, "POL-01")
        self.assertEqual(chunked.metadata.doc_title, "Chinh sach hoan tra")

    def test_manifest_entries_detect_expired_and_group_by_code(self) -> None:
        self.assertTrue(is_expired_policy_status("Hết hiệu lực từ 01/06/2026"))
        self.assertTrue(is_expired_policy_status("Expired policy"))
        self.assertFalse(is_expired_policy_status("Đang áp dụng"))
        self.assertFalse(is_expired_policy_status(None))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "return_refund1"
            root.mkdir()
            v1 = root / "27_shopviet_hang_hoa_v1.pdf"
            v2 = root / "28_shopviet_hang_hoa_v2.pdf"
            v1.write_bytes(b"%PDF-1")
            v2.write_bytes(b"%PDF-2")
            manifest = root / DEFAULT_CORPUS_MANIFEST
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "file": "27_shopviet_hang_hoa_v1.pdf",
                            "code": "CS-27",
                            "merchant_id": "shopviet_default",
                            "status": "Hết hiệu lực từ 01/06/2026",
                        },
                        {
                            "file": "28_shopviet_hang_hoa_v2.pdf",
                            "code": "CS-27",
                            "merchant_id": "shopviet_default",
                            "status": "Đang áp dụng",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            entries = load_manifest_entries(manifest)
            self.assertTrue(entries["27_shopviet_hang_hoa_v1.pdf"].is_expired)
            self.assertFalse(entries["28_shopviet_hang_hoa_v2.pdf"].is_expired)
            self.assertEqual(entries["27_shopviet_hang_hoa_v1.pdf"].code, "CS-27")

            # Without policy_code: legacy distinct doc_ids
            self.assertNotEqual(
                stable_directory_doc_id(v1, root, "shopviet_default"),
                stable_directory_doc_id(v2, root, "shopviet_default"),
            )
            # With policy_code: shared doc_id across v1 and v2
            self.assertEqual(
                stable_directory_doc_id(v1, root, "shopviet_default", policy_code="CS-27"),
                stable_directory_doc_id(v2, root, "shopviet_default", policy_code="CS-27"),
            )

    def test_service_retire_marks_retired_and_cleans_stores_and_manifest(self) -> None:
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        repository = PostgresDocumentRepository("sqlite:///:memory:", engine=engine)
        deleted_vectors: list[tuple[str, int]] = []
        deleted_keywords: list[tuple[str, int]] = []

        class RecordingStore:
            def __init__(self, sink: list[tuple[str, int]]) -> None:
                self.sink = sink

            def load(self, document, *, version: int) -> int:
                return 1

            def index_document(self, document, *, version: int) -> int:
                return 1

            def delete_version(self, *, doc_id: str, version: int) -> None:
                self.sink.append((doc_id, version))

        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "published_versions.json"
            service = DocumentVersionService(
                repository,
                manifest_path=manifest_path,
                vector_store=RecordingStore(deleted_vectors),
                keyword_index=RecordingStore(deleted_keywords),
            )
            service.update(
                merchant_id="shopviet_default",
                doc_id="doc_v1",
                content=b"policy v1",
                source_name="27_v1.pdf",
                storage_key="27_v1.pdf",
                file_type="pdf",
                process=lambda _content, doc_id: Embedding_Document(
                    metadata=DocumentMetadata(
                        doc_id=doc_id,
                        merchant_id="shopviet_default",
                        source="27_v1.pdf",
                        file_type="pdf",
                    )
                ),
            )
            self.assertEqual(repository.get_published_versions("shopviet_default"), {"doc_v1": 1})
            self.assertIn("doc_v1", json.loads(manifest_path.read_text(encoding="utf-8")))

            retired = service.retire("doc_v1")
            self.assertEqual(retired, 1)
            self.assertIsNone(service.retire("doc_v1"))
            self.assertEqual(repository.get_published_versions("shopviet_default"), {})
            self.assertEqual(deleted_vectors, [("doc_v1", 1)])
            self.assertEqual(deleted_keywords, [("doc_v1", 1)])
            self.assertNotIn("doc_v1", json.loads(manifest_path.read_text(encoding="utf-8")))
        engine.dispose()

    def test_main_retire_expired_and_skip_expired_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "return_refund1"
            root.mkdir()
            v1 = root / "27_shopviet_hang_hoa_v1.pdf"
            v2 = root / "28_shopviet_hang_hoa_v2.pdf"
            v1.write_bytes(b"%PDF-1")
            v2.write_bytes(b"%PDF-2")
            (root / DEFAULT_CORPUS_MANIFEST).write_text(
                json.dumps(
                    [
                        {
                            "file": "27_shopviet_hang_hoa_v1.pdf",
                            "code": "CS-27",
                            "merchant_id": "shopviet_default",
                            "status": "Hết hiệu lực từ 01/06/2026",
                        },
                        {
                            "file": "28_shopviet_hang_hoa_v2.pdf",
                            "code": "CS-27",
                            "merchant_id": "shopviet_default",
                            "status": "Đang áp dụng",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            expected_v1_id = stable_directory_doc_id(v1, root, "shopviet_default")
            retired_ids: list[str] = []

            fake_service = MagicMock()
            fake_service.retire.side_effect = lambda doc_id: retired_ids.append(doc_id) or 1

            fake_settings = MagicMock()
            fake_settings.allowed_file_extensions = (".pdf", ".md")
            fake_settings.storage_settings.postgres_url_value = "sqlite:///:memory:"
            fake_settings.storage_settings.published_versions_manifest = str(
                Path(directory) / "published_versions.json"
            )

            with (
                patch.object(ingest_to_storage, "configure_logging"),
                patch.object(ingest_to_storage, "get_settings", return_value=fake_settings),
                patch.object(ingest_to_storage, "PostgresDocumentRepository", return_value=MagicMock()),
                patch.object(ingest_to_storage, "QdrantDB", return_value=MagicMock()),
                patch.object(ingest_to_storage, "create_elasticsearch_keyword_index", return_value=MagicMock()),
                patch.object(ingest_to_storage, "DocumentVersionService", return_value=fake_service),
                patch.object(ingest_to_storage, "Sentence_transformer") as mock_embedder,
            ):
                exit_code = ingest_to_storage.main([str(root), "--retire-expired"])

            self.assertEqual(exit_code, 0)
            self.assertEqual(retired_ids, [expected_v1_id])
            mock_embedder.assert_not_called()

            # Now verify --skip-expired + --group-by-code only ingests v2 with shared code doc_id
            updated_calls: list[tuple[str, str]] = []
            fake_ingest_service = MagicMock()
            fake_ingest_service.update.side_effect = lambda **kwargs: (
                updated_calls.append((kwargs["doc_id"], kwargs["source_name"]))
                or UpdateResult(doc_id=kwargs["doc_id"], version_number=1, status="READY")
            )
            fake_validator = MagicMock()
            fake_validator.run.side_effect = lambda p: MagicMock(
                local_path=Path(p),
                file_type="pdf",
            )
            with (
                patch.object(ingest_to_storage, "configure_logging"),
                patch.object(ingest_to_storage, "get_settings", return_value=fake_settings),
                patch.object(ingest_to_storage, "PostgresDocumentRepository", return_value=MagicMock()),
                patch.object(ingest_to_storage, "QdrantDB", return_value=MagicMock()),
                patch.object(ingest_to_storage, "create_elasticsearch_keyword_index", return_value=MagicMock()),
                patch.object(ingest_to_storage, "IngestionPipeline", return_value=MagicMock()),
                patch.object(ingest_to_storage, "DocumentCleaner", return_value=MagicMock()),
                patch.object(ingest_to_storage, "Sentence_transformer", return_value=MagicMock()),
                patch.object(ingest_to_storage, "SourceValidator", return_value=fake_validator),
                patch.object(ingest_to_storage, "DocumentVersionService", return_value=fake_ingest_service),
            ):
                exit_code_skip = ingest_to_storage.main(
                    [str(root), "--skip-expired", "--group-by-code", "--skip-graph"]
                )

            self.assertEqual(exit_code_skip, 0)
            expected_code_id = stable_directory_doc_id(
                v2, root, "shopviet_default", policy_code="CS-27"
            )
            self.assertEqual(updated_calls, [(expected_code_id, "28_shopviet_hang_hoa_v2.pdf")])


if __name__ == "__main__":
    unittest.main()
