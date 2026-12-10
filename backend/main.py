"""Runnable entry point for the return-processing API.

Run from the repository root with either::

    python -m backend.main
    uvicorn backend.main:app --reload

The API reads its configuration from the process environment and the repository
root ``.env`` file. Set ``ENABLE_POLICY_RETRIEVAL=true`` to connect the optional
PostgreSQL/Qdrant/Elasticsearch policy search stack during application startup.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env")


def _enabled(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _build_policy_agent() -> tuple[Any, Any]:
    """Create the RAG-backed policy worker and return it with its pipeline."""
    from agent.agents.policy.graph import PolicyAgentGraph
    from rag.core.config import get_settings
    from rag.document_store.document.repository import PostgresDocumentRepository
    from rag.retrieval.config import get_retrieval_settings
    from rag.retrieval.factory import create_retrieval_pipeline
    from rag.search.factory import create_elasticsearch_keyword_index
    from rag.search.vietnamese_tokenizer import VietnameseTokenizer
    from rag.vector_db.qdrant_db import QdrantDB

    app_settings = get_settings()
    storage = app_settings.storage_settings
    repository = PostgresDocumentRepository(storage.postgres_url_value)
    retrieval_settings = get_retrieval_settings()
    tokenizer = VietnameseTokenizer(
        stop_words=retrieval_settings.bm25_stop_words,
        remove_stop_words=retrieval_settings.bm25_remove_stop_words,
    )
    vector_backend = QdrantDB(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=os.getenv("QDRANT_COLLECTION", QdrantDB.DEFAULT_COLLECTION),
    )
    keyword_backend = create_elasticsearch_keyword_index(
        storage,
        tokenizer=tokenizer,
    )
    pipeline = create_retrieval_pipeline(
        storage,
        vector_backend=vector_backend,
        repository=repository,
        keyword_backend=keyword_backend,
        tokenizer=tokenizer,
        retrieval_settings=retrieval_settings,
    )
    return PolicyAgentGraph(pipeline), pipeline


def create_backend_app() -> FastAPI:
    """Compose the manager and optional policy search into the HTTP app."""
    from agent.orchestration.graph import ManagerAgentGraph
    from backend.api.app import create_app

    policy_agent = None
    retrieval_pipeline = None
    if _enabled("ENABLE_POLICY_RETRIEVAL"):
        policy_agent, retrieval_pipeline = _build_policy_agent()

    manager = ManagerAgentGraph(policy_agent=policy_agent)
    app = create_app(manager)

    @app.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Liveness endpoint; it does not probe database or search services."""
        return {"status": "ok"}

    if retrieval_pipeline is not None:
        app.add_event_handler("shutdown", retrieval_pipeline.close)

    return app


app = create_backend_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("BACKEND_HOST", "127.0.0.1"),
        port=int(os.getenv("BACKEND_PORT", "8000")),
    )
