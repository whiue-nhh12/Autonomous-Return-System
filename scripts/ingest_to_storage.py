"""Ingest local documents and publish chunks to configured storage backends."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import monotonic, sleep
from typing import Protocol
from uuid import uuid4

from observability.config import configure_logging
from rag.chunking.chunker import DocumentChunker
from rag.classifier.graph_classifier import GraphClassifier
from rag.cleaning.cleaner import DocumentCleaner
from rag.core.config import get_settings
from rag.core.schemas.chunking_schemas import Chunking_Block, Chunking_Document
from rag.core.schemas.cleaning_schemas import Cleaned_Document
from rag.core.schemas.embedding_schemas import Embedding_Document
from rag.core.schemas.ingestion_schemas import DocumentMetadata, ParsedDocument
from rag.document_store.document.repository import PostgresDocumentRepository
from rag.document_store.document.service import DocumentVersionService
from rag.embedding.embedding import Sentence_transformer
from rag.graph.pipeline import GraphRagPipeline
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.policy_metadata import extract_policy_metadata
from rag.ingestion.validator import SourceValidator
from rag.retrieval.query_encoder import SentenceTransformerQueryEncoder
from rag.search.factory import create_elasticsearch_keyword_index
from rag.vector_db.qdrant_db import QdrantDB


class IngestionRunner(Protocol):
    def run(self, source: str) -> ParsedDocument:
        ...


class Cleaner(Protocol):
    def run(self, parsed: ParsedDocument) -> Cleaned_Document:
        ...


class Chunker(Protocol):
    def run(self, cleaned: Cleaned_Document) -> Chunking_Document:
        ...


class Embedder(Protocol):
    def run(self, chunked: Chunking_Document) -> Embedding_Document:
        ...


class _LazyRuleEncoder:
    """Reuse the ingest embedding model for GraphRAG rules without eager loading in tests."""

    def __init__(self, embedder: Sentence_transformer) -> None:
        self._embedder = embedder
        self._encoder: SentenceTransformerQueryEncoder | None = None

    def encode(self, query: str) -> list[float]:
        if self._encoder is None:
            self._encoder = SentenceTransformerQueryEncoder(model=self._embedder.load_model())
        return self._encoder.encode(query)


_RETRY_IN_RE = re.compile(
    r"try again in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)
_DURATION_MULTIPLIERS = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}


class DailyRateLimitError(RuntimeError):
    """Raised when Groq hits a daily quota (TPD/RPD) or exceeds the retry wait cap."""


@dataclass
class _PacingState:
    last_request_at: float | None = None


class _RateLimitRetryingGenerator:
    """Pace GraphRAG LLM calls and retry transient Groq 429 limits cleanly."""

    _RETRY_DELAYS_SECONDS = (5.0, 10.0, 20.0, 40.0, 60.0, 90.0)

    def __init__(
        self,
        generator,
        *,
        min_interval_seconds: float = 0.0,
        max_retry_wait_seconds: float = 120.0,
        pacing_state: _PacingState | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        clock_fn: Callable[[], float] = monotonic,
    ) -> None:
        self._generator = generator
        self._min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._max_retry_wait_seconds = float(max_retry_wait_seconds)
        self._pacing = pacing_state if pacing_state is not None else _PacingState()
        self._sleep = sleep_fn
        self._clock = clock_fn

    def _pace_before_request(self) -> None:
        if self._min_interval_seconds <= 0 or self._pacing.last_request_at is None:
            return
        elapsed = self._clock() - self._pacing.last_request_at
        remaining = self._min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        for attempt, delay in enumerate((*self._RETRY_DELAYS_SECONDS, None)):
            self._pace_before_request()
            try:
                response = self._generator.generate(
                    prompt,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                )
                self._pacing.last_request_at = self._clock()
                return response
            except Exception as exc:
                self._pacing.last_request_at = self._clock()
                message = str(exc).casefold()
                if not _is_groq_rate_limit_error(exc, message):
                    raise
                retry_after = _parse_retry_after_seconds(exc)
                if _is_daily_rate_limit_error(message):
                    raise DailyRateLimitError(
                        f"Groq daily quota reached (TPD/RPD): {exc}"
                    ) from exc
                if retry_after is not None and retry_after > self._max_retry_wait_seconds:
                    raise DailyRateLimitError(
                        f"Groq requested a {retry_after:.1f}s wait "
                        f"(exceeds --graph-max-retry-wait={self._max_retry_wait_seconds:.1f}s): {exc}"
                    ) from exc
                if delay is None:
                    raise DailyRateLimitError(
                        "Groq rate limit persisted after "
                        f"{len(self._RETRY_DELAYS_SECONDS)} retries: {exc}"
                    ) from exc
                requested_wait = retry_after + 1.0 if retry_after is not None else delay
                wait_seconds = min(self._max_retry_wait_seconds, max(delay, requested_wait))
                print(
                    "  Groq rate limit (429); retrying this GraphRAG request "
                    f"in {wait_seconds:.1f}s ({attempt + 1}/{len(self._RETRY_DELAYS_SECONDS)})."
                )
                self._sleep(wait_seconds)


def _is_groq_rate_limit_error(exc: Exception, message: str | None = None) -> bool:
    message = message if message is not None else str(exc).casefold()
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    return (
        ("rate_limit_exceeded" in message or "rate limit reached" in message)
        and ("429" in message or "try again in" in message)
    )


def _is_daily_rate_limit_error(message: str) -> bool:
    return any(
        token in message
        for token in ("tokens per day", "(tpd)", "requests per day", "(rpd)")
    )


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header is not None:
            try:
                parsed = float(str(raw_header).strip())
            except ValueError:
                parsed = None
            if parsed is not None and parsed > 0:
                return parsed

    match = _RETRY_IN_RE.search(str(exc))
    if not match:
        return None
    total = 0.0
    for amount, unit in _DURATION_PART_RE.findall(match.group(1)):
        total += float(amount) * _DURATION_MULTIPLIERS[unit.lower()]
    return total if total > 0 else None


class _GraphSyncCheckpoint:
    """Persist completed GraphRAG document versions so reruns do not burn quota."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, object]] = self._load()

    def _load(self) -> dict[str, dict[str, object]]:
        if not self.path.is_file():
            return {}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(loaded, dict):
            return {}
        return {
            key: value
            for key, value in loaded.items()
            if isinstance(key, str) and isinstance(value, dict)
        }

    def is_synced(self, doc_id: str, version_number: int, *, postgres) -> bool:
        entry = self._entries.get(doc_id)
        if entry is not None and entry.get("version") == version_number:
            persisted = int(entry.get("persisted_chunks", 0) or 0)
            if persisted == 0:
                return True
        return bool(postgres.has_synced_chunks(doc_id, version_number))

    def mark_synced(
        self,
        doc_id: str,
        *,
        version_number: int,
        merchant_id: str,
        persisted_chunks: int,
        eligible_blocks: int,
    ) -> None:
        self._entries[doc_id] = {
            "version": version_number,
            "merchant_id": merchant_id,
            "persisted_chunks": persisted_chunks,
            "eligible_blocks": eligible_blocks,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary_path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.path)


def process_document_content(
    content: bytes,
    doc_id: str,
    *,
    merchant_id: str | None = None,
    source_name: str,
    file_suffix: str,
    ingestion: IngestionRunner,
    cleaner: Cleaner,
    chunker: Chunker,
    embedder: Embedder,
    classifier: GraphClassifier | None = None,
    on_chunked: Callable[[Chunking_Document], None] | None = None,
    manifest_entry: ManifestEntry | None = None,
) -> Embedding_Document:
    """Run parsing, cleaning, chunking, and embedding for a stored document version."""
    cleaned = _clean_document_content(
        content,
        doc_id,
        source_name=source_name,
        merchant_id=merchant_id,
        file_suffix=file_suffix,
        ingestion=ingestion,
        cleaner=cleaner,
        manifest_entry=manifest_entry,
    )
    chunked = chunker.run(cleaned)
    if classifier is not None:
        classifier.run(chunked)
    if on_chunked is not None:
        on_chunked(chunked)
    embedded = embedder.run(chunked)
    if embedded.metadata is None or embedded.metadata.doc_id != doc_id:
        raise ValueError("Embedding stage did not preserve the database document ID")
    return embedded


def _load_chunked_document_from_vector_store(
    vector_store: QdrantDB | None,
    *,
    doc_id: str,
    version_number: int,
    merchant_id: str,
    source_name: str,
    file_type: str,
    manifest_entry: ManifestEntry | None = None,
) -> Chunking_Document | None:
    """Reconstruct a Chunking_Document from indexed Qdrant chunks to preserve chunk_ids."""
    fetch_fn = getattr(vector_store, "get_doc_chunks", None)
    if not callable(fetch_fn):
        return None
    hits = fetch_fn(
        doc_id,
        version=version_number,
        chunk_indices=None,
        merchant_id=merchant_id,
    )
    if not isinstance(hits, list) or not hits:
        return None
    if not all(isinstance(getattr(hit, "chunk_id", None), str) and hit.chunk_id for hit in hits):
        return None

    first_payload = hits[0].metadata if isinstance(getattr(hits[0], "metadata", None), Mapping) else {}
    metadata_fields: dict[str, str] = {}
    for field_name in (
        "policy_code",
        "doc_title",
        "version_label",
        "effective_status",
        "scope_summary",
    ):
        value = first_payload.get(field_name)
        if isinstance(value, str) and value.strip():
            metadata_fields[field_name] = value.strip()
    if manifest_entry is not None:
        if "policy_code" not in metadata_fields and manifest_entry.code:
            metadata_fields["policy_code"] = manifest_entry.code
        if "effective_status" not in metadata_fields and manifest_entry.status:
            metadata_fields["effective_status"] = manifest_entry.status

    blocks: list[Chunking_Block] = []
    for hit in hits:
        payload = hit.metadata if isinstance(hit.metadata, Mapping) else {}
        raw_text = str(payload.get("raw_text") or hit.text or "")
        contextualized_text = str(payload.get("contextualized_text") or hit.text or raw_text)
        subsection = payload.get("subsection")
        topic = payload.get("topic")
        blocks.append(
            Chunking_Block(
                block_id=hit.chunk_id,
                chunk_index=int(hit.chunk_index),
                top_heading=str(payload.get("top_heading") or ""),
                section=str(payload.get("section") or ""),
                subsection=[str(item) for item in subsection] if isinstance(subsection, list) else [],
                topic=[str(item) for item in topic] if isinstance(topic, list) and topic else ["all"],
                raw_text=raw_text,
                contextualized_text=contextualized_text,
                hierachical_path=str(payload.get("hierarchical_path") or ""),
            )
        )

    metadata = DocumentMetadata(
        doc_id=doc_id,
        source=source_name,
        file_type=file_type,
        merchant_id=merchant_id,
        **metadata_fields,
    )
    return Chunking_Document(metadata=metadata, block=blocks, block_number=len(blocks))


def _clean_document_content(
    content: bytes,
    doc_id: str,
    *,
    merchant_id: str | None = None,
    source_name: str,
    file_suffix: str,
    ingestion: IngestionRunner,
    cleaner: Cleaner,
    manifest_entry: ManifestEntry | None = None,
) -> Cleaned_Document:
    """Parse and clean source content without running chunking or embedding."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        parsed: ParsedDocument = ingestion.run(str(temporary_path))
        parsed.metadata = parsed.metadata.model_copy(
            update={"doc_id": doc_id, "source": source_name, "merchant_id": merchant_id}
        )
        cleaned = cleaner.run(parsed)
        extracted_meta = extract_policy_metadata(
            cleaned.blocks,
            source_name=source_name,
            manifest_code=manifest_entry.code if manifest_entry is not None else None,
            manifest_status=manifest_entry.status if manifest_entry is not None else None,
        )
        if cleaned.metadata is not None:
            cleaned.metadata = cleaned.metadata.model_copy(update=extracted_meta)
        return cleaned
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def collect_sources(source: Path, allowed_extensions: Sequence[str]) -> list[Path]:
    """Return a single supported file or all supported files under a directory."""
    source = source.expanduser().resolve()
    supported_extensions = {extension.lower() for extension in allowed_extensions}
    if source.is_file():
        if source.suffix.lower() not in supported_extensions:
            raise ValueError(f"Unsupported file extension: {source.suffix or '(none)'}")
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Source path does not exist or is not a file/directory: {source}")

    files = sorted(
        (
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in supported_extensions
        ),
        key=lambda path: path.relative_to(source).as_posix().casefold(),
    )
    if not files:
        raise ValueError(f"No supported documents found in directory: {source}")
    return files


DEFAULT_CORPUS_MANIFEST = "generated_corpus_manifest.json"
_EXPIRED_STATUS_MARKERS = (
    "hết hiệu lực",
    "het hieu luc",
    "expired",
    "retired",
    "superseded",
    "inactive",
)


@dataclass(frozen=True)
class ManifestEntry:
    file_key: str
    merchant_id: str
    code: str | None = None
    status: str | None = None
    is_expired: bool = False


def is_expired_policy_status(status: str | None) -> bool:
    """Return True when a manifest status string marks a policy as expired/retired."""
    if not isinstance(status, str) or not status.strip():
        return False
    folded = status.strip().casefold()
    return any(marker in folded for marker in _EXPIRED_STATUS_MARKERS)


def _normalize_manifest_key(raw_path: str) -> str:
    normalized = PurePosixPath(raw_path.strip().replace("\\", "/")).as_posix()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.casefold()


def load_manifest_entries(manifest_path: Path) -> dict[str, ManifestEntry]:
    """Load file -> ManifestEntry metadata from a corpus manifest JSON array."""
    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {resolved}")
    try:
        entries = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in manifest {resolved}: {exc}") from exc
    if not isinstance(entries, list):
        raise TypeError(f"Manifest {resolved} must contain a JSON array of document entries")

    parsed: dict[str, ManifestEntry] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"Manifest entry #{index} in {resolved} must be a JSON object")
        raw_file = entry.get("file")
        raw_merchant = entry.get("merchant_id")
        if not isinstance(raw_file, str) or not raw_file.strip():
            raise ValueError(f"Manifest entry #{index} in {resolved} is missing a valid 'file'")
        if not isinstance(raw_merchant, str) or not raw_merchant.strip():
            raise ValueError(
                f"Manifest entry #{index} ({raw_file!r}) in {resolved} is missing a valid 'merchant_id'"
            )
        key = _normalize_manifest_key(raw_file)
        merchant_id = raw_merchant.strip()
        existing = parsed.get(key)
        if existing is not None and existing.merchant_id != merchant_id:
            raise ValueError(
                f"Manifest {resolved} has conflicting merchant_id values for {raw_file!r}"
            )
        raw_code = entry.get("code")
        code = raw_code.strip() if isinstance(raw_code, str) and raw_code.strip() else None
        raw_status = entry.get("status")
        status = raw_status.strip() if isinstance(raw_status, str) and raw_status.strip() else None
        parsed[key] = ManifestEntry(
            file_key=key,
            merchant_id=merchant_id,
            code=code,
            status=status,
            is_expired=is_expired_policy_status(status),
        )
    return parsed


def load_manifest_merchants(manifest_path: Path) -> dict[str, str]:
    """Load a file -> merchant_id mapping from a corpus manifest JSON array."""
    return {key: entry.merchant_id for key, entry in load_manifest_entries(manifest_path).items()}


def _lookup_manifest_entry(
    document_path: Path,
    source: Path,
    manifest_entries: Mapping[str, ManifestEntry],
) -> ManifestEntry | None:
    rel_key = (
        document_path.relative_to(source).as_posix().casefold()
        if source.is_dir()
        else document_path.name.casefold()
    )
    return manifest_entries.get(rel_key) or manifest_entries.get(document_path.name.casefold())


def resolve_manifest_path(
    source: Path,
    *,
    manifest: Path | None = None,
    ignore_manifest: bool = False,
) -> Path | None:
    """Resolve explicit manifest path or auto-detect generated_corpus_manifest.json."""
    if manifest is not None and ignore_manifest:
        raise ValueError("--manifest and --ignore-manifest cannot be used together")
    if ignore_manifest:
        return None
    if manifest is not None:
        return manifest.expanduser().resolve()
    if source.is_dir():
        candidate = source / DEFAULT_CORPUS_MANIFEST
        if candidate.is_file():
            return candidate
    return None


def resolve_ingestion_plan(
    source: Path,
    sources: Sequence[Path],
    *,
    default_merchant_id: str | None = None,
    manifest_merchants: Mapping[str, str] | None = None,
) -> list[tuple[Path, str]]:
    """Pair each source document with its resolved merchant_id."""
    fallback = default_merchant_id.strip() if isinstance(default_merchant_id, str) else ""
    merchants = manifest_merchants or {}
    planned: list[tuple[Path, str]] = []
    missing: list[str] = []

    for document_path in sources:
        rel_key = (
            document_path.relative_to(source).as_posix().casefold()
            if source.is_dir()
            else document_path.name.casefold()
        )
        merchant_id = merchants.get(rel_key) or merchants.get(document_path.name.casefold()) or fallback
        if not merchant_id:
            missing.append(rel_key)
        else:
            planned.append((document_path, merchant_id))

    if missing:
        sample = ", ".join(missing[:5])
        extra = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise ValueError(
            f"Missing merchant_id for {len(missing)} file(s): {sample}{extra}. "
            "Pass --merchant-id as a fallback or add them to the manifest."
        )
    return planned


def slice_ingestion_plan(
    planned_sources: Sequence[tuple[Path, str]],
    *,
    start: int = 1,
    limit: int | None = None,
) -> list[tuple[int, Path, str]]:
    """Return 1-based indexed slice of planned documents for batched runs."""
    if start < 1:
        raise ValueError("--start must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be >= 1")
    if start > len(planned_sources):
        raise ValueError(
            f"--start={start} exceeds total document count ({len(planned_sources)})"
        )
    end = len(planned_sources) if limit is None else min(len(planned_sources), start - 1 + limit)
    return [
        (index, document_path, merchant_id)
        for index, (document_path, merchant_id) in enumerate(
            planned_sources[start - 1 : end],
            start=start,
        )
    ]


def stable_directory_doc_id(
    source: Path,
    root: Path,
    merchant_id: str,
    *,
    policy_code: str | None = None,
) -> str:
    """Derive a repeatable ID for a file ingested from a directory batch."""
    cleaned_code = policy_code.strip().casefold() if isinstance(policy_code, str) else ""
    if cleaned_code:
        identity = f"{(merchant_id or '').strip()}/{root.name.casefold()}/code/{cleaned_code}"
    else:
        relative_path = source.resolve().relative_to(root.resolve()).as_posix().casefold()
        identity = f"{(merchant_id or '').strip()}/{root.name.casefold()}/{relative_path}"
    return f"batch_{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest local documents into PostgreSQL, search indexes, and GraphRAG."
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        help="Supported document file or directory to ingest (optional when using --retire-doc-id)",
    )
    parser.add_argument(
        "--merchant-id",
        help=(
            "Trusted merchant scope for this ingestion batch "
            "(acts as fallback for files not listed in a corpus manifest)"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help=(
            "Optional JSON corpus manifest mapping each file to merchant_id "
            f"(auto-loads {DEFAULT_CORPUS_MANIFEST} from a directory when present)"
        ),
    )
    parser.add_argument(
        "--ignore-manifest",
        action="store_true",
        help=f"Ignore {DEFAULT_CORPUS_MANIFEST} and apply --merchant-id to every file",
    )
    parser.add_argument(
        "--skip-expired",
        action="store_true",
        help="Skip manifest entries whose status marks the policy as expired/retired",
    )
    parser.add_argument(
        "--group-by-code",
        action="store_true",
        help="Derive shared doc_id from manifest policy 'code' so newer versions supersede older ones",
    )
    parser.add_argument(
        "--retire-doc-id",
        action="append",
        default=[],
        help="Retire an already-published doc_id from PostgreSQL, Qdrant, and Elasticsearch (repeatable)",
    )
    parser.add_argument(
        "--retire-expired",
        action="store_true",
        help="Retire previously published legacy directory doc_ids for expired entries in the manifest",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="Skip GraphRAG classification, extraction, and Neo4j sync",
    )
    parser.add_argument(
        "--reprocess-graph",
        action="store_true",
        help="Re-run GraphRAG even for document versions already recorded as synced",
    )
    parser.add_argument(
        "--graph-delay",
        type=float,
        default=3.0,
        help="Minimum pause in seconds between GraphRAG LLM calls (default: 3.0; 0 to disable)",
    )
    parser.add_argument(
        "--graph-doc-delay",
        type=float,
        default=5.0,
        help="Cooldown in seconds between documents after GraphRAG runs (default: 5.0; 0 to disable)",
    )
    parser.add_argument(
        "--graph-max-retry-wait",
        type=float,
        default=120.0,
        help="Maximum seconds to wait on a single 429 retry before stopping cleanly (default: 120.0)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="1-based start index in the sorted document list (default: 1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of documents to process in this run",
    )
    parser.add_argument("--doc-id", help="Existing logical ID (single-file input only)")
    parser.add_argument("--storage-key", help="Storage reference (single-file input only)")
    parser.add_argument(
        "--model",
        default=Sentence_transformer.DEFAULT_MODEL,
        help="Sentence-transformers model name or local model path",
    )
    parser.add_argument("--max-chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    return parser


def _run_retire_mode(
    *,
    doc_ids: Sequence[str],
    settings,
) -> int:
    trace_id = str(uuid4())
    repository = PostgresDocumentRepository(settings.storage_settings.postgres_url_value)
    vector_store: QdrantDB | None = None
    keyword_index = None
    try:
        vector_store = QdrantDB(url=os.getenv("QDRANT_URL", "http://localhost:6333"), trace_id=trace_id)
        keyword_index = create_elasticsearch_keyword_index(settings.storage_settings)
        version_service = DocumentVersionService(
            repository,
            manifest_path=settings.storage_settings.published_versions_manifest,
            vector_store=vector_store,
            keyword_index=keyword_index,
        )
        retired_count = 0
        for doc_id in dict.fromkeys(item.strip() for item in doc_ids if item.strip()):
            retired_version = version_service.retire(doc_id)
            if retired_version is not None:
                retired_count += 1
                print(f"Retired: {doc_id} (version {retired_version}).")
            else:
                print(f"Already inactive or missing: {doc_id}.")
        print(f"Retire summary: retired={retired_count}, requested={len(set(doc_ids))}.")
        return 0
    finally:
        if vector_store is not None:
            vector_store.close()
        if keyword_index is not None:
            keyword_index.close()
        repository.engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.graph_delay < 0:
        parser.error("--graph-delay must be >= 0")
    if args.graph_doc_delay < 0:
        parser.error("--graph-doc-delay must be >= 0")
    if args.graph_max_retry_wait <= 0:
        parser.error("--graph-max-retry-wait must be > 0")

    settings = get_settings()
    retire_targets: list[str] = [doc_id.strip() for doc_id in args.retire_doc_id if doc_id.strip()]
    if args.source is None:
        if not retire_targets:
            parser.error("source is required unless --retire-doc-id is provided")
        return _run_retire_mode(doc_ids=retire_targets, settings=settings)

    source = args.source.expanduser().resolve()
    try:
        sources = collect_sources(source, settings.allowed_file_extensions)
        manifest_path = resolve_manifest_path(
            source,
            manifest=args.manifest,
            ignore_manifest=args.ignore_manifest,
        )
        manifest_entries = load_manifest_entries(manifest_path) if manifest_path else {}
        manifest_merchants = {key: entry.merchant_id for key, entry in manifest_entries.items()}
        planned_sources = resolve_ingestion_plan(
            source,
            sources,
            default_merchant_id=args.merchant_id,
            manifest_merchants=manifest_merchants,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.retire_expired:
        if not source.is_dir() or not manifest_entries:
            parser.error("--retire-expired requires a source directory with a corpus manifest")
        for document_path, file_merchant_id in planned_sources:
            entry = _lookup_manifest_entry(document_path, source, manifest_entries)
            if entry is not None and entry.is_expired:
                retire_targets.append(
                    stable_directory_doc_id(document_path, source, file_merchant_id)
                )
        if not retire_targets:
            print("No expired documents found in manifest to retire.")
            return 0
        return _run_retire_mode(doc_ids=retire_targets, settings=settings)

    if retire_targets:
        return _run_retire_mode(doc_ids=retire_targets, settings=settings)

    skipped_expired = 0
    if args.skip_expired and manifest_entries:
        active_sources: list[tuple[Path, str]] = []
        for document_path, file_merchant_id in planned_sources:
            entry = _lookup_manifest_entry(document_path, source, manifest_entries)
            if entry is not None and entry.is_expired:
                skipped_expired += 1
                continue
            active_sources.append((document_path, file_merchant_id))
        planned_sources = active_sources
        if not planned_sources:
            print(f"Skipped {skipped_expired} expired document(s); no active documents left to ingest.")
            return 0

    try:
        selected_sources = slice_ingestion_plan(
            planned_sources,
            start=args.start,
            limit=args.limit,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if source.is_dir() and (args.doc_id is not None or args.storage_key is not None):
        parser.error("--doc-id and --storage-key can only be used with a single file")

    total_sources = len(planned_sources)
    unique_merchants = len({merchant_id for _, _, merchant_id in selected_sources})
    manifest_note = manifest_path.name if manifest_path else "none"
    graph_note = (
        "skipped"
        if args.skip_graph
        else f"enabled (delay={args.graph_delay:g}s, doc_delay={args.graph_doc_delay:g}s)"
    )
    range_note = (
        f" [{selected_sources[0][0]}..{selected_sources[-1][0]}/{total_sources}]"
        if len(selected_sources) != total_sources
        else ""
    )
    expired_note = f", skipped_expired={skipped_expired}" if skipped_expired else ""
    print(
        f"Prepared {len(selected_sources)} document(s){range_note} across {unique_merchants} merchant(s) "
        f"(manifest={manifest_note}{expired_note}, graph={graph_note})."
    )

    trace_id = str(uuid4())
    repository = PostgresDocumentRepository(settings.storage_settings.postgres_url_value)
    vector_store: QdrantDB | None = None
    keyword_index = None
    graph_pipeline: GraphRagPipeline | None = None
    graph_checkpoint: _GraphSyncCheckpoint | None = None
    failures = 0
    processed_count = 0
    try:
        vector_store = QdrantDB(url=os.getenv("QDRANT_URL", "http://localhost:6333"), trace_id=trace_id)
        repository.create_schema()
        vector_store.create_collection()
        vector_store.create_payload_indexes()
        keyword_index = create_elasticsearch_keyword_index(settings.storage_settings)

        ingestion = IngestionPipeline(settings=settings, trace_id=trace_id)
        cleaner = DocumentCleaner(trace_id=trace_id)
        embedder = Sentence_transformer(model_name=args.model, trace_id=trace_id)
        if not args.skip_graph:
            graph_pipeline = GraphRagPipeline.from_settings(settings, trace_id=trace_id)
            if getattr(graph_pipeline, "rule_encoder", None) is None:
                graph_pipeline.rule_encoder = _LazyRuleEncoder(embedder)
            shared_pacing = _PacingState()
            # TPM limits reserve the configured completion budget up front. Keep the
            # extraction response concise, pace requests, and retry transient Groq 429s.
            graph_pipeline.extractor.max_tokens = min(graph_pipeline.extractor.max_tokens, 3000)
            graph_pipeline.extractor.generator = _RateLimitRetryingGenerator(
                graph_pipeline.extractor.generator,
                min_interval_seconds=args.graph_delay,
                max_retry_wait_seconds=args.graph_max_retry_wait,
                pacing_state=shared_pacing,
            )
            graph_pipeline.classifier.generator = _RateLimitRetryingGenerator(
                graph_pipeline.classifier.generator,
                min_interval_seconds=args.graph_delay,
                max_retry_wait_seconds=args.graph_max_retry_wait,
                pacing_state=shared_pacing,
            )
            graph_pipeline.create_schema()
            graph_pipeline.flush_pending()
            graph_checkpoint = _GraphSyncCheckpoint(
                Path(settings.storage_settings.published_versions_manifest).with_name(
                    "graph_synced_versions.json"
                )
            )
        version_service = DocumentVersionService(
            repository,
            manifest_path=settings.storage_settings.published_versions_manifest,
            vector_store=vector_store,
            keyword_index=keyword_index,
        )

        for batch_pos, (global_index, document_path, file_merchant_id) in enumerate(
            selected_sources,
            start=1,
        ):
            published_version: int | None = None
            ran_graph = False
            processed_count += 1
            try:
                validated_source = SourceValidator(settings=settings).run(str(document_path))
                content = validated_source.local_path.read_bytes()
                source_name = (
                    document_path.relative_to(source).as_posix()
                    if source.is_dir()
                    else document_path.name
                )
                manifest_entry = (
                    _lookup_manifest_entry(document_path, source, manifest_entries)
                    if manifest_entries
                    else None
                )
                doc_id = (
                    stable_directory_doc_id(
                        document_path,
                        source,
                        file_merchant_id,
                        policy_code=(
                            manifest_entry.code
                            if args.group_by_code and manifest_entry is not None
                            else None
                        ),
                    )
                    if source.is_dir()
                    else args.doc_id
                )
                chunked_documents: dict[str, Chunking_Document] = {}

                def _process_document(
                    document_bytes: bytes,
                    assigned_doc_id: str,
                    *,
                    merchant_id: str = file_merchant_id,
                    doc_source_name: str = source_name,
                    file_suffix: str = document_path.suffix.lower(),
                    doc_manifest_entry: ManifestEntry | None = manifest_entry,
                    captured_chunked: dict[str, Chunking_Document] = chunked_documents,
                ) -> Embedding_Document:
                    return process_document_content(
                        document_bytes,
                        assigned_doc_id,
                        merchant_id=merchant_id,
                        source_name=doc_source_name,
                        file_suffix=file_suffix,
                        ingestion=ingestion,
                        cleaner=cleaner,
                        chunker=DocumentChunker(
                            max_chunk_size=args.max_chunk_size,
                            overlap=args.overlap,
                            trace_id=trace_id,
                        ),
                        embedder=embedder,
                        manifest_entry=doc_manifest_entry,
                        # Run Groq classification in graph_pipeline.run() after publishing
                        # so external LLM rate limits never leave FAILED document_versions rows.
                        classifier=None,
                        on_chunked=lambda doc: captured_chunked.__setitem__(assigned_doc_id, doc),
                    )

                result = version_service.update(
                    merchant_id=file_merchant_id,
                    doc_id=doc_id,
                    content=content,
                    source_name=source_name,
                    storage_key=args.storage_key or str(document_path),
                    file_type=validated_source.file_type,
                    process=_process_document,
                )
                published_version = result.version_number
                chunked = chunked_documents.pop(result.doc_id, None)
                graph_already_synced = (
                    graph_pipeline is not None
                    and graph_checkpoint is not None
                    and not args.reprocess_graph
                    and result.no_op
                    and graph_checkpoint.is_synced(
                        result.doc_id,
                        result.version_number,
                        postgres=graph_pipeline.postgres,
                    )
                )
                if result.no_op and chunked is None and graph_pipeline is not None and not graph_already_synced:
                    chunked = _load_chunked_document_from_vector_store(
                        vector_store,
                        doc_id=result.doc_id,
                        version_number=result.version_number,
                        merchant_id=file_merchant_id,
                        source_name=source_name,
                        file_type=validated_source.file_type,
                        manifest_entry=manifest_entry,
                    )
                    if chunked is None:
                        cleaned = _clean_document_content(
                            content,
                            result.doc_id,
                            merchant_id=file_merchant_id,
                            source_name=source_name,
                            file_suffix=document_path.suffix.lower(),
                            ingestion=ingestion,
                            cleaner=cleaner,
                            manifest_entry=manifest_entry,
                        )
                        chunked = DocumentChunker(
                            max_chunk_size=args.max_chunk_size,
                            overlap=args.overlap,
                            trace_id=trace_id,
                        ).run(cleaned)
                if chunked is not None and graph_pipeline is not None and not graph_already_synced:
                    graph_result = graph_pipeline.run(
                        chunked,
                        version_number=result.version_number,
                    )
                    ran_graph = True
                    if graph_checkpoint is not None:
                        graph_checkpoint.mark_synced(
                            result.doc_id,
                            version_number=result.version_number,
                            merchant_id=file_merchant_id,
                            persisted_chunks=graph_result.persisted_chunk_count,
                            eligible_blocks=graph_result.graph_worthy_block_count,
                        )
                    print(
                        "  GraphRAG: "
                        f"{graph_result.graph_worthy_block_count}/"
                        f"{graph_result.classified_block_count} blocks eligible; "
                        f"{graph_result.persisted_chunk_count} chunks, "
                        f"{graph_result.entity_count} entities, "
                        f"{graph_result.rule_count} rules persisted."
                    )
                if graph_already_synced:
                    state = "Unchanged (GraphRAG synced)"
                else:
                    state = "Unchanged" if result.no_op else "Published"
                print(
                    f"[{global_index}/{total_sources}] {state}: {result.doc_id} "
                    f"version {result.version_number} (merchant={file_merchant_id}, file={source_name})."
                )
                if ran_graph and args.graph_doc_delay > 0 and batch_pos < len(selected_sources):
                    print(
                        f"  Cooldown {args.graph_doc_delay:g}s before next GraphRAG document..."
                    )
                    sleep(args.graph_doc_delay)
            except DailyRateLimitError as exc:
                failures += 1
                print(
                    f"[{global_index}/{total_sources}] Stopped on Groq quota limit: {str(exc)!a}\n"
                    f"  Resume later with --start {global_index} "
                    "(or rerun the same command; synced GraphRAG documents are skipped automatically)."
                )
                break
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if published_version is None:
                    print(
                        f"[{global_index}/{total_sources}] Failed: "
                        f"{str(document_path)!a}: {str(exc)!a}"
                    )
                else:
                    print(
                        f"[{global_index}/{total_sources}] Published version {published_version}, "
                        f"but GraphRAG processing failed: {str(exc)!a}"
                    )
        print(f"Finished: {processed_count - failures} succeeded, {failures} failed.")
        return 1 if failures else 0
    finally:
        if keyword_index is not None:
            keyword_index.close()
        if graph_pipeline is not None:
            graph_pipeline.close()
        if vector_store is not None:
            vector_store.close()
        repository.engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
