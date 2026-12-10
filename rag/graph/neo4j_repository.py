"""Neo4j persistence for policy/entity nodes and graph relationships."""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

from rag.core.schemas.graphrag_schemas import (
    GraphEvidence,
    GraphSyncPayload,
    PolicyRule,
    QueryResult,
    QueryUnderstanding,
)

_LOGGER = logging.getLogger(__name__)
_INTERNAL_RULE_PROPERTIES = {"embedding", "requirements_text", "exclusions_text"}
_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


class Neo4jDriver(Protocol):
    def session(self):
        ...

    def close(self) -> None:
        ...


class Neo4jGraphRepository:
    def __init__(
        self,
        *,
        uri: str,
        username: str,
        password: str,
        driver=None,
    ) -> None:
        if driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:
                raise ImportError(
                    "Neo4jGraphRepository requires the neo4j Python driver. "
                    "Install it with: pip install neo4j"
                ) from exc
            driver = GraphDatabase.driver(uri, auth=(username, password))
        self.driver: Neo4jDriver = driver

    def create_schema(self) -> None:
        statements = (
            ("CREATE CONSTRAINT graph_entity_id IF NOT EXISTS FOR (node:Entity) REQUIRE node.id IS UNIQUE"),
            ("CREATE CONSTRAINT graph_policy_rule_id IF NOT EXISTS FOR (node:PolicyRule) REQUIRE node.id IS UNIQUE"),
            ("CREATE CONSTRAINT graph_chunk_ref_id IF NOT EXISTS FOR (node:GraphChunkRef) REQUIRE node.chunk_id IS UNIQUE"),
            ("CREATE CONSTRAINT graph_policy_document_id IF NOT EXISTS FOR (node:PolicyDocument) REQUIRE node.id IS UNIQUE"),
            ("CREATE INDEX graph_policy_rule_merchant_id IF NOT EXISTS FOR (node:PolicyRule) ON (node.merchant_id)"),
            ("CREATE INDEX graph_chunk_ref_merchant_id IF NOT EXISTS FOR (node:GraphChunkRef) ON (node.merchant_id)"),
            ("CREATE INDEX graph_policy_document_merchant_code IF NOT EXISTS FOR (node:PolicyDocument) ON (node.merchant_id, node.policy_code)"),
            (
                "CREATE FULLTEXT INDEX graph_policy_rule_fulltext IF NOT EXISTS "
                "FOR (r:PolicyRule) ON EACH [r.product, r.condition, r.action, "
                "r.requirements_text, r.exclusions_text, r.doc_title, r.rule_summary]"
            ),
            (
                "CREATE VECTOR INDEX graph_policy_rule_embedding IF NOT EXISTS "
                "FOR (r:PolicyRule) ON (r.embedding) "
                "OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}}"
            ),
        )
        with self.driver.session() as session:
            for statement in statements:
                session.run(statement).consume()

    def list_policy_rules(self, *, merchant_id: str) -> list[PolicyRule]:
        merchant_id = _require_merchant_id(merchant_id)
        with self.driver.session() as session:
            result = session.run(
                "MATCH (rule:PolicyRule {merchant_id: $merchant_id}) RETURN properties(rule) AS properties",
                merchant_id=merchant_id,
            )
            return [self._validate_rule(record["properties"]) for record in result]

    def query_policy_rules(
        self,
        query: QueryUnderstanding,
        *,
        merchant_id: str,
        limit: int = 20,
        published_versions: dict[str, int] | None = None,
        query_vector: list[float] | None = None,
        min_score: float = 0.0,
    ) -> list[QueryResult]:
        """Find policy rules via structured, vector, fulltext, and 2-hop graph channels."""
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        merchant_id = _require_merchant_id(merchant_id)
        if published_versions is not None and not published_versions:
            return []

        published_keys = (
            [f"{doc_id}:{ver}" for doc_id, ver in published_versions.items()]
            if published_versions is not None
            else None
        )
        candidates_by_id: dict[str, dict[str, Any]] = {}

        with self.driver.session() as session:
            structured_rows = self._query_structured(
                session,
                query,
                merchant_id=merchant_id,
                published_keys=published_keys,
                limit=max(limit * 2, limit),
            )
            self._merge_channel_rows(candidates_by_id, structured_rows, weight=0.55)

            if query_vector:
                vector_rows = self._query_vector(
                    session,
                    query_vector=query_vector,
                    merchant_id=merchant_id,
                    published_keys=published_keys,
                    limit=max(limit * 2, limit),
                )
                self._merge_channel_rows(candidates_by_id, vector_rows, weight=0.35)

            fulltext_query = self._build_fulltext_query(query)
            if fulltext_query and (len(candidates_by_id) < limit or not structured_rows):
                fulltext_rows = self._query_fulltext(
                    session,
                    fulltext_query=fulltext_query,
                    merchant_id=merchant_id,
                    published_keys=published_keys,
                    limit=max(limit * 2, limit),
                )
                self._merge_channel_rows(candidates_by_id, fulltext_rows, weight=0.25)

            anchor_ids = [
                rid
                for rid, _ in sorted(
                    candidates_by_id.items(),
                    key=lambda item: (-item[1]["score"], item[0]),
                )[: min(4, limit)]
            ]
            if anchor_ids:
                neighbor_rows = self._query_graph_neighbors(
                    session,
                    anchor_ids=anchor_ids,
                    merchant_id=merchant_id,
                    published_keys=published_keys,
                    limit=limit,
                )
                self._merge_channel_rows(candidates_by_id, neighbor_rows, weight=0.20)

        ranked = sorted(
            candidates_by_id.values(),
            key=lambda item: (-item["score"], item["rule_id"]),
        )
        results: list[QueryResult] = []
        for entry in ranked:
            score = max(0.0, min(1.0, float(entry["score"])))
            if score < min_score:
                continue
            rule = self._validate_rule(entry["rule_props"])
            results.append(
                QueryResult(
                    rule_id=rule.id,
                    rule=rule,
                    evidence=GraphEvidence(
                        rule_id=rule.id,
                        source_chunks=entry["chunk_ids"],
                        evidence_text=entry["evidence_text"],
                    ),
                    score=score,
                )
            )
            if len(results) >= limit:
                break
        return results

    def _query_structured(
        self,
        session,
        query: QueryUnderstanding,
        *,
        merchant_id: str,
        published_keys: list[str] | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        products = list(query.products)
        product_categories = [cat.value for cat in query.product_categories]
        conditions = list(query.conditions)
        item_conditions = [item.value for item in (query.item_conditions or [])]
        rule_types = [rt.value for rt in query.rule_types]
        return_reasons = [rr.value for rr in query.return_reasons]
        policy_codes = [code.upper() for code in query.policy_codes]

        requested = (
            (1 if products else 0)
            + (1 if product_categories else 0)
            + (1 if item_conditions else 0)
            + (1 if conditions else 0)
            + (1 if rule_types else 0)
            + (1 if return_reasons else 0)
            + (1 if policy_codes else 0)
            + (1 if query.include_exclusions else 0)
            + (1 if query.version_hint else 0)
            + (1 if query.customer_type else 0)
            + (1 if query.purchase_age_days is not None else 0)
            + (1 if query.action else 0)
        )
        if requested <= 0:
            return []

        records = session.run(
            """
            MATCH (rule:PolicyRule {merchant_id: $merchant_id})
            WHERE ($published_keys IS NULL OR rule.doc_id IS NULL
                   OR (rule.doc_id + ':' + toString(coalesce(rule.version_number, 1))) IN $published_keys)
            WITH rule,
                CASE WHEN size($products) > 0 AND any(p IN $products WHERE
                    toLower(coalesce(rule.product, '')) CONTAINS toLower(p)
                    OR toLower(coalesce(rule.doc_title, '')) CONTAINS toLower(p)
                    OR toLower(coalesce(rule.condition, '')) CONTAINS toLower(p)
                ) THEN 1 ELSE 0 END +
                CASE WHEN size($product_categories) > 0 AND rule.product_category IN $product_categories THEN 1 ELSE 0 END +
                CASE WHEN size($item_conditions) > 0 AND any(ic IN $item_conditions
                    WHERE ic IN coalesce(rule.item_conditions, [])) THEN 1 ELSE 0 END +
                CASE WHEN size($conditions) > 0 AND any(c IN $conditions WHERE
                    toLower(coalesce(rule.condition, '')) CONTAINS toLower(c)
                    OR toLower(coalesce(rule.exclusions_text, '')) CONTAINS toLower(c)
                    OR toLower(coalesce(rule.requirements_text, '')) CONTAINS toLower(c)
                    OR toLower(coalesce(rule.action, '')) CONTAINS toLower(c)
                ) THEN 1 ELSE 0 END +
                CASE WHEN size($rule_types) > 0 AND rule.rule_type IN $rule_types THEN 1 ELSE 0 END +
                CASE WHEN size($return_reasons) > 0 AND rule.return_reason IN $return_reasons THEN 1 ELSE 0 END +
                CASE WHEN size($policy_codes) > 0 AND toUpper(coalesce(rule.policy_code, '')) IN $policy_codes THEN 1 ELSE 0 END +
                CASE WHEN $include_exclusions AND size(coalesce(rule.exclusions, [])) > 0 THEN 1 ELSE 0 END +
                CASE WHEN $version_hint IS NOT NULL AND toLower(coalesce(rule.version_label, '')) = toLower($version_hint) THEN 1 ELSE 0 END +
                CASE WHEN $customer_type IS NOT NULL AND toLower(coalesce(rule.customer_type, '')) CONTAINS toLower($customer_type) THEN 1 ELSE 0 END +
                CASE WHEN $action IS NOT NULL AND (
                    toLower(coalesce(rule.action, '')) CONTAINS toLower($action)
                    OR toLower(coalesce(rule.requirements_text, '')) CONTAINS toLower($action)
                ) THEN 1 ELSE 0 END +
                CASE WHEN $purchase_age_days IS NOT NULL AND rule.window_max IS NOT NULL
                    AND (
                        toLower(coalesce(rule.window_text, '')) CONTAINS 'ngày'
                        OR toLower(coalesce(rule.window_text, '')) CONTAINS 'calendar day'
                        OR toLower(coalesce(rule.window_text, '')) CONTAINS 'calendar-day'
                        OR toLower(coalesce(rule.window_text, '')) CONTAINS ' day'
                        OR toLower(coalesce(rule.window_text, '')) CONTAINS 'days'
                    )
                    AND NOT toLower(coalesce(rule.window_text, '')) CONTAINS 'làm việc'
                    AND NOT toLower(coalesce(rule.window_text, '')) CONTAINS 'business'
                    AND NOT toLower(coalesce(rule.window_text, '')) CONTAINS 'working'
                    AND rule.window_max >= $purchase_age_days THEN 1 ELSE 0 END AS matched
            WITH rule, matched, $requested AS requested
            WHERE matched > 0
            OPTIONAL MATCH (rule)-[support:SUPPORTED_BY]->(chunk:GraphChunkRef)
            WHERE chunk.merchant_id = $merchant_id
            RETURN properties(rule) AS rule,
                   collect(DISTINCT chunk.chunk_id) AS chunk_ids,
                   collect(DISTINCT support.evidence_text) AS evidence_text,
                   toFloat(matched) / requested AS score
            ORDER BY score DESC, rule.id
            LIMIT $limit
            """,
            merchant_id=merchant_id,
            published_keys=published_keys,
            products=products,
            product_categories=product_categories,
            item_conditions=item_conditions,
            conditions=conditions,
            rule_types=rule_types,
            return_reasons=return_reasons,
            policy_codes=policy_codes,
            include_exclusions=bool(query.include_exclusions),
            version_hint=query.version_hint,
            customer_type=query.customer_type,
            purchase_age_days=query.purchase_age_days,
            action=query.action,
            requested=requested,
            limit=limit,
        )
        return self._consume_records(records)

    def _query_vector(
        self,
        session,
        *,
        query_vector: list[float],
        merchant_id: str,
        published_keys: list[str] | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        try:
            records = session.run(
                """
                CALL db.index.vector.queryNodes('graph_policy_rule_embedding', $vec_limit, $query_vector)
                YIELD node AS rule, score
                WHERE rule.merchant_id = $merchant_id
                  AND ($published_keys IS NULL OR rule.doc_id IS NULL
                       OR (rule.doc_id + ':' + toString(coalesce(rule.version_number, 1))) IN $published_keys)
                OPTIONAL MATCH (rule)-[support:SUPPORTED_BY]->(chunk:GraphChunkRef)
                WHERE chunk.merchant_id = $merchant_id
                RETURN properties(rule) AS rule,
                       collect(DISTINCT chunk.chunk_id) AS chunk_ids,
                       collect(DISTINCT support.evidence_text) AS evidence_text,
                       score AS score
                ORDER BY score DESC, rule.id
                LIMIT $limit
                """,
                vec_limit=max(limit * 3, 20),
                query_vector=query_vector,
                merchant_id=merchant_id,
                published_keys=published_keys,
                limit=limit,
            )
            return self._consume_records(records)
        except Exception:
            _LOGGER.debug("Neo4j vector index query unavailable; continuing without vector channel", exc_info=True)
            return []

    def _query_fulltext(
        self,
        session,
        *,
        fulltext_query: str,
        merchant_id: str,
        published_keys: list[str] | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        try:
            records = session.run(
                """
                CALL db.index.fulltext.queryNodes('graph_policy_rule_fulltext', $ft_query)
                YIELD node AS rule, score
                WHERE rule.merchant_id = $merchant_id
                  AND ($published_keys IS NULL OR rule.doc_id IS NULL
                       OR (rule.doc_id + ':' + toString(coalesce(rule.version_number, 1))) IN $published_keys)
                OPTIONAL MATCH (rule)-[support:SUPPORTED_BY]->(chunk:GraphChunkRef)
                WHERE chunk.merchant_id = $merchant_id
                RETURN properties(rule) AS rule,
                       collect(DISTINCT chunk.chunk_id) AS chunk_ids,
                       collect(DISTINCT support.evidence_text) AS evidence_text,
                       score / (1.0 + score) AS score
                ORDER BY score DESC, rule.id
                LIMIT $limit
                """,
                ft_query=fulltext_query,
                merchant_id=merchant_id,
                published_keys=published_keys,
                limit=limit,
            )
            return self._consume_records(records)
        except Exception:
            _LOGGER.debug("Neo4j fulltext index query unavailable; continuing without fulltext channel", exc_info=True)
            return []

    def _query_graph_neighbors(
        self,
        session,
        *,
        anchor_ids: list[str],
        merchant_id: str,
        published_keys: list[str] | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        try:
            records = session.run(
                """
                MATCH (anchor:PolicyRule {merchant_id: $merchant_id})
                WHERE anchor.id IN $anchor_ids
                CALL {
                    WITH anchor
                    MATCH (anchor)<-[:HAS_RULE]-(doc:PolicyDocument {merchant_id: $merchant_id})-[:HAS_RULE|REFERENCES*1..2]->(rel_node)
                    OPTIONAL MATCH (rel_node)-[:HAS_RULE]->(ref_rule:PolicyRule)
                    WITH coalesce(ref_rule, rel_node) AS candidate
                    WHERE candidate:PolicyRule
                    RETURN candidate
                    UNION
                    WITH anchor
                    MATCH (anchor)-[:SUPPORTED_BY]->(:GraphChunkRef)<-[:MENTIONED_IN]-(:Entity)-[:MENTIONED_IN]->(:GraphChunkRef)<-[:SUPPORTED_BY]-(candidate:PolicyRule)
                    RETURN candidate
                }
                WITH DISTINCT candidate AS rule
                WHERE rule.merchant_id = $merchant_id
                  AND NOT rule.id IN $anchor_ids
                  AND ($published_keys IS NULL OR rule.doc_id IS NULL
                       OR (rule.doc_id + ':' + toString(coalesce(rule.version_number, 1))) IN $published_keys)
                OPTIONAL MATCH (rule)-[support:SUPPORTED_BY]->(chunk:GraphChunkRef)
                WHERE chunk.merchant_id = $merchant_id
                RETURN properties(rule) AS rule,
                       collect(DISTINCT chunk.chunk_id) AS chunk_ids,
                       collect(DISTINCT support.evidence_text) AS evidence_text,
                       0.6 AS score
                LIMIT $limit
                """,
                anchor_ids=anchor_ids,
                merchant_id=merchant_id,
                published_keys=published_keys,
                limit=limit,
            )
            return self._consume_records(records)
        except Exception:
            _LOGGER.debug("Neo4j 2-hop graph expansion unavailable; skipping", exc_info=True)
            return []

    @staticmethod
    def _consume_records(records) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if records is None:
            return rows
        for record in records:
            rule_props = record.get("rule") if hasattr(record, "get") else record["rule"]
            if not isinstance(rule_props, dict) or not rule_props.get("id"):
                continue
            chunk_ids = [item for item in (record.get("chunk_ids") or []) if item]
            raw_evidence = record.get("evidence_text") or []
            evidence_text = [
                text
                for group in raw_evidence
                for text in (group if isinstance(group, list) else [group])
                if text
            ]
            rows.append(
                {
                    "rule_id": str(rule_props["id"]),
                    "rule_props": rule_props,
                    "chunk_ids": chunk_ids,
                    "evidence_text": evidence_text,
                    "score": max(0.0, float(record.get("score") or 0.0)),
                }
            )
        return rows

    @staticmethod
    def _merge_channel_rows(
        candidates_by_id: dict[str, dict[str, Any]],
        rows: list[dict[str, Any]],
        *,
        weight: float,
    ) -> None:
        for row in rows:
            rule_id = row["rule_id"]
            weighted_score = row["score"] * weight
            existing = candidates_by_id.get(rule_id)
            if existing is None:
                candidates_by_id[rule_id] = {
                    "rule_id": rule_id,
                    "rule_props": row["rule_props"],
                    "chunk_ids": list(dict.fromkeys(row["chunk_ids"])),
                    "evidence_text": list(dict.fromkeys(row["evidence_text"])),
                    "score": weighted_score,
                }
            else:
                existing["score"] += weighted_score
                existing["chunk_ids"] = list(dict.fromkeys([*existing["chunk_ids"], *row["chunk_ids"]]))
                existing["evidence_text"] = list(
                    dict.fromkeys([*existing["evidence_text"], *row["evidence_text"]])
                )

    @staticmethod
    def _build_fulltext_query(query: QueryUnderstanding) -> str:
        raw_parts = [
            query.raw_query or "",
            *query.products,
            *query.conditions,
            query.action or "",
        ]
        tokens: list[str] = []
        for part in raw_parts:
            escaped = _LUCENE_SPECIAL_RE.sub(r"\\\1", part).strip()
            for token in escaped.split():
                if len(token) >= 2 and token.casefold() not in {t.casefold() for t in tokens}:
                    tokens.append(token)
        return " ".join(tokens[:16])

    @staticmethod
    def _validate_rule(properties: dict[str, Any]) -> PolicyRule:
        cleaned = {
            key: value
            for key, value in properties.items()
            if key not in _INTERNAL_RULE_PROPERTIES
        }
        return PolicyRule.model_validate(cleaned)

    def upsert(self, payload: GraphSyncPayload) -> None:
        data = payload.model_dump(mode="json")
        with self.driver.session() as session:
            session.execute_write(self._upsert_transaction, data)

    @staticmethod
    def _upsert_transaction(transaction, data: dict) -> None:
        chunk = data["chunk"]
        merchant_id = chunk["merchant_id"]
        doc_id = chunk.get("doc_id")
        transaction.run(
            """
            MERGE (chunk:GraphChunkRef {chunk_id: $chunk_id})
            SET chunk.doc_id = $doc_id,
                chunk.merchant_id = $merchant_id,
                chunk.version_number = $version_number,
                chunk.hierarchical_path = $hierarchical_path
            """,
            chunk_id=chunk["chunk_id"],
            doc_id=doc_id,
            merchant_id=merchant_id,
            version_number=chunk["version_number"],
            hierarchical_path=chunk["hierarchical_path"],
        ).consume()

        for entity in data["extraction"]["entities"]:
            transaction.run(
                """
                MATCH (chunk:GraphChunkRef {chunk_id: $chunk_id})
                MERGE (entity:Entity {id: $id})
                SET entity.name = $name,
                    entity.canonical_name = $canonical_name,
                    entity.source_chunks = reduce(
                        accumulated = coalesce(entity.source_chunks, []),
                        source_chunk_id IN $source_chunks |
                        CASE WHEN source_chunk_id IN accumulated
                            THEN accumulated
                            ELSE accumulated + source_chunk_id
                        END
                        )
                MERGE (entity)-[:MENTIONED_IN]->(chunk)
                """,
                **entity,
                chunk_id=chunk["chunk_id"],
            ).consume()

        evidence_by_rule = {item["rule_id"]: item for item in data["evidence"]}
        rule_embeddings = data.get("rule_embeddings") or {}
        first_rule = data["extraction"]["rules"][0] if data["extraction"]["rules"] else {}
        has_doc_scope = bool(doc_id and isinstance(merchant_id, str) and merchant_id.strip())
        doc_key = f"{merchant_id}:{doc_id}" if has_doc_scope else None
        if has_doc_scope and doc_key is not None:
            doc_policy_code = first_rule.get("policy_code")
            transaction.run(
                """
                MERGE (doc:PolicyDocument {id: $doc_key})
                SET doc.doc_id = $doc_id,
                    doc.merchant_id = $merchant_id,
                    doc.version_number = $version_number,
                    doc.policy_code = coalesce($policy_code, doc.policy_code),
                    doc.doc_title = coalesce($doc_title, doc.doc_title),
                    doc.version_label = coalesce($version_label, doc.version_label),
                    doc.source_name = coalesce($source_name, doc.source_name)
                """,
                doc_key=doc_key,
                doc_id=doc_id,
                merchant_id=merchant_id,
                version_number=chunk["version_number"],
                policy_code=doc_policy_code,
                doc_title=first_rule.get("doc_title"),
                version_label=first_rule.get("version_label"),
                source_name=first_rule.get("source_name"),
            ).consume()
            if doc_policy_code:
                # Resolve forward references created when referencing docs were ingested earlier.
                transaction.run(
                    """
                    MATCH (doc:PolicyDocument {id: $doc_key})
                    MATCH (src:PolicyDocument {merchant_id: $merchant_id})-[:HAS_RULE]->(r:PolicyRule)
                    WHERE src.doc_id <> $doc_id
                      AND $policy_code IN coalesce(r.referenced_policy_codes, [])
                    MERGE (src)-[:REFERENCES]->(doc)
                    """,
                    doc_key=doc_key,
                    merchant_id=merchant_id,
                    doc_id=doc_id,
                    policy_code=doc_policy_code,
                ).consume()

        for rule in data["extraction"]["rules"]:
            properties = {key: value for key, value in rule.items() if key not in ("id", "source_chunks")}
            properties["requirements_text"] = " | ".join(rule.get("requirements") or ())
            properties["exclusions_text"] = " | ".join(rule.get("exclusions") or ())
            embedding = rule_embeddings.get(rule["id"])
            if embedding:
                properties["embedding"] = embedding
            transaction.run(
                """
                MATCH (chunk:GraphChunkRef {chunk_id: $chunk_id})
                MERGE (rule:PolicyRule {id: $id})
                SET rule += $properties
                SET rule.merchant_id = $merchant_id
                REMOVE rule.window_days
                SET rule.source_chunks = reduce(
                    accumulated = coalesce(rule.source_chunks, []),
                    source_chunk_id IN $source_chunks |
                    CASE WHEN source_chunk_id IN accumulated
                        THEN accumulated
                        ELSE accumulated + source_chunk_id
                    END
                )
                MERGE (rule)-[:SUPPORTED_BY]->(chunk)
                """,
                id=rule["id"],
                properties=properties,
                source_chunks=rule["source_chunks"],
                chunk_id=chunk["chunk_id"],
                merchant_id=merchant_id,
            ).consume()
            if has_doc_scope and doc_key is not None:
                transaction.run(
                    """
                    MATCH (doc:PolicyDocument {id: $doc_key})
                    MATCH (rule:PolicyRule {id: $rule_id})
                    MERGE (doc)-[:HAS_RULE]->(rule)
                    """,
                    doc_key=doc_key,
                    rule_id=rule["id"],
                ).consume()
                for ref_code in rule.get("referenced_policy_codes") or ():
                    transaction.run(
                        """
                        MATCH (doc:PolicyDocument {id: $doc_key})
                        MATCH (target:PolicyDocument {merchant_id: $merchant_id, policy_code: $ref_code})
                        WHERE target.doc_id <> $doc_id
                        MERGE (doc)-[:REFERENCES]->(target)
                        """,
                        doc_key=doc_key,
                        merchant_id=merchant_id,
                        doc_id=doc_id,
                        ref_code=ref_code,
                    ).consume()
            evidence = evidence_by_rule.get(rule["id"])
            if evidence is not None and evidence["evidence_text"]:
                transaction.run(
                    """
                    MATCH (rule:PolicyRule {id: $rule_id})
                    MATCH (chunk:GraphChunkRef {chunk_id: $chunk_id})
                    MERGE (rule)-[support:SUPPORTED_BY]->(chunk)
                    SET support.evidence_text = $evidence_text
                    """,
                    rule_id=rule["id"],
                    chunk_id=chunk["chunk_id"],
                    evidence_text=evidence["evidence_text"],
                ).consume()

    def close(self) -> None:
        self.driver.close()


def _require_merchant_id(merchant_id: str | None) -> str:
    if not isinstance(merchant_id, str) or not merchant_id.strip():
        raise ValueError("merchant_id is required")
    return merchant_id.strip()
