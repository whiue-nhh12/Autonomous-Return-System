"""Canonicalize extracted entities and rules."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import PurePosixPath

from rag.core.schemas.graphrag_schemas import Entity, ExtractionResult, PolicyRule
from rag.core.schemas.ingestion_schemas import DocumentMetadata

_POLICY_REF_RE = re.compile(r"\b(CS[-_ ]?\d+[A-Z0-9]*)\b", re.IGNORECASE)


def build_rule_summary(rule: PolicyRule) -> str:
    """Build a compact structured summary for rule embedding and provenance display."""
    header_parts = [
        part
        for part in (rule.policy_code, rule.doc_title, rule.version_label)
        if isinstance(part, str) and part.strip()
    ]
    body_parts: list[str] = []
    if rule.product:
        body_parts.append(f"Sản phẩm: {rule.product}")
    elif rule.product_category is not None:
        body_parts.append(f"Nhóm: {rule.product_category.value}")
    if rule.condition:
        body_parts.append(f"Điều kiện: {rule.condition}")
    if rule.action:
        body_parts.append(f"Xử lý: {rule.action}")
    if rule.window_text:
        body_parts.append(f"Thời hạn: {rule.window_text}")
    if rule.requirements:
        body_parts.append(f"Yêu cầu: {'; '.join(rule.requirements[:4])}")
    if rule.exclusions:
        body_parts.append(f"Ngoại lệ: {'; '.join(rule.exclusions[:4])}")
    prefix = f"[{' | '.join(header_parts)}] " if header_parts else ""
    return f"{prefix}{' | '.join(body_parts)}".strip()


class GraphNormalizer:
    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self.aliases = {
            self.normalize_text(alias): self._clean(canonical)
            for alias, canonical in (aliases or {}).items()
        }

    def normalize(
        self,
        extraction: ExtractionResult,
        *,
        doc_metadata: DocumentMetadata | None = None,
        version_number: int | None = None,
        chunk_text: str = "",
    ) -> ExtractionResult:
        entities: list[Entity] = []
        for entity in extraction.entities:
            name = self._clean(entity.name)
            canonical = self.aliases.get(self.normalize_text(name), self._clean(entity.canonical_name or name))
            source_chunks = [extraction.chunk_id]
            entities.append(
                entity.model_copy(
                    update={
                        "id": self._stable_id("entity", canonical),
                        "name": name,
                        "canonical_name": canonical,
                        "source_chunk_id": extraction.chunk_id,
                        "source_chunks": source_chunks,
                    }
                )
            )

        doc_id = doc_metadata.doc_id if doc_metadata is not None else None
        policy_code = doc_metadata.policy_code if doc_metadata is not None else None
        doc_title = doc_metadata.doc_title if doc_metadata is not None else None
        version_label = doc_metadata.version_label if doc_metadata is not None else None
        source_name = (
            PurePosixPath(doc_metadata.source.replace("\\", "/")).name
            if doc_metadata is not None and doc_metadata.source
            else None
        )
        referenced_codes = self._extract_policy_references(chunk_text, self_code=policy_code)

        rules: list[PolicyRule] = []
        for rule in extraction.rules:
            values = {
                "rule_type": rule.rule_type,
                "return_reason": rule.return_reason,
                "product_category": rule.product_category,
                "product": self._canonical_field(rule.product),
                "item_conditions": rule.item_conditions,
                "condition": self._canonical_field(rule.condition),
                "customer_type": self._canonical_field(rule.customer_type),
                "action": self._canonical_field(rule.action),
                "who_pay_ship": rule.who_pay_ship,
                "window_text": rule.window_text,
                "window_min": rule.window_min,
                "window_max": rule.window_max,
                "requirements": self._unique([self._clean(item) for item in rule.requirements if self._clean(item)]),
                "exclusions": self._unique([self._clean(item) for item in rule.exclusions if self._clean(item)]),
                "source_chunks": [extraction.chunk_id],
                "source_chunk_id": extraction.chunk_id,
                "doc_id": rule.doc_id or doc_id,
                "version_number": rule.version_number if rule.version_number is not None else version_number,
                "policy_code": rule.policy_code or policy_code,
                "doc_title": rule.doc_title or doc_title,
                "version_label": rule.version_label or version_label,
                "source_name": rule.source_name or source_name,
                "referenced_policy_codes": self._unique([*rule.referenced_policy_codes, *referenced_codes]),
            }
            stable_keys = [
                *(("doc_id", "policy_code", "version_label") if values["doc_id"] else ()),
                "rule_type",
                "return_reason",
                "product_category",
                "product",
                "item_conditions",
                "condition",
                "customer_type",
                "action",
                "who_pay_ship",
                "window_text",
                "window_min",
                "window_max",
            ]
            stable_content = "|".join(
                str(getattr(values[key], "value", values[key]) or "")
                for key in stable_keys
            )
            updated_rule = rule.model_copy(
                update={
                    **values,
                    "id": self._stable_id("rule", stable_content),
                }
            )
            summary = build_rule_summary(updated_rule)
            if summary:
                updated_rule = updated_rule.model_copy(update={"rule_summary": summary})
            rules.append(updated_rule)
        return extraction.model_copy(update={"entities": entities, "rules": rules})

    @staticmethod
    def _extract_policy_references(text: str, *, self_code: str | None) -> list[str]:
        if not text:
            return []
        refs: list[str] = []
        self_folded = (self_code or "").strip().upper()
        for match in _POLICY_REF_RE.finditer(text):
            cleaned = match.group(1).strip().upper().replace("_", "-").replace(" ", "")
            if cleaned.startswith("CS") and len(cleaned) > 2 and cleaned[2] != "-":
                cleaned = f"CS-{cleaned[2:]}"
            if cleaned and cleaned != self_folded and cleaned not in refs:
                refs.append(cleaned)
        return refs

    @staticmethod
    def normalize_text(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    def _canonical_field(self, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = self._clean(value)
        return self.aliases.get(self.normalize_text(cleaned), cleaned)

    @staticmethod
    def _clean(value: str) -> str:
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip()

    @staticmethod
    def _stable_id(kind: str, value: str) -> str:
        digest = hashlib.sha256(GraphNormalizer.normalize_text(value).encode("utf-8")).hexdigest()[:32]
        return f"{kind}_{digest}"

    @staticmethod
    def _unique(values: list[str | None]) -> list[str]:
        return list(dict.fromkeys(value for value in values if value))
