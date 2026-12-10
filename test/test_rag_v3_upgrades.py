from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from rag.chunking import DocumentChunker
from rag.core.llm.text_generation import GeminiTextGenerator, _call_with_retry
from rag.core.schemas.cleaning_schemas import Cleaned_Document
from rag.core.schemas.graphrag_schemas import (
    ExtractionResult,
    GraphEvidence,
    PolicyRule,
    ProductCategory,
    QueryResult,
    QueryUnderstanding,
)
from rag.core.schemas.ingestion_schemas import BlockType, ContentBlock, DocumentMetadata
from rag.core.schemas.retrieval_schemas import Query, RetrieveResult
from rag.core.schemas.search_schemas import SearchHit
from rag.embedding import Sentence_transformer
from rag.graph.extractor import GraphExtractor
from rag.graph.neo4j_repository import Neo4jGraphRepository
from rag.graph.normalizer import GraphNormalizer
from rag.graph.rule_linker import RuleLinker
from rag.ingestion.policy_metadata import extract_policy_metadata
from rag.retrieval.hybrid_search import HybridSearch
from rag.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from rag.retrieval.query_classifier import QueryClassifier
from rag.retrieval.query_rewriter import LLMQueryRewriter
from rag.search.elasticsearch_index import ElasticsearchKeywordIndex
from rag.search.vietnamese_tokenizer import VietnameseTokenizer
from rag.vector_db.qdrant_db import QdrantDB
from scripts.query import _generate_answer, _retrieval_context


class _FakeEncoder:
    def encode(self, sentences, *, batch_size, normalize_embeddings, convert_to_numpy):
        del batch_size, normalize_embeddings, convert_to_numpy
        return [[0.1] * Sentence_transformer.EMBEDDING_DIMENSION for _ in sentences]


class _FakeEsClient:
    def __init__(self) -> None:
        self.search_calls: list[dict] = []
        self.indices = SimpleNamespace(exists=lambda *, index: False, create=lambda **kwargs: None)

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return {"hits": {"hits": []}}


class _FakeGenerator:
    def __init__(self, response: str = "ok") -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        del max_tokens, timeout_seconds
        self.prompts.append(prompt)
        return self.response


class TestV3Upgrades(unittest.TestCase):
    def test_transient_retry_handles_503_and_skips_non_transient(self) -> None:
        calls = 0

        def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return "recovered"

        with patch("rag.core.llm.text_generation.time.sleep") as mock_sleep:
            self.assertEqual(_call_with_retry(flaky, max_retries=2, base_delay=0.5), "recovered")
        self.assertEqual(calls, 2)
        self.assertEqual(mock_sleep.call_count, 1)

        non_transient_calls = 0

        def invalid():
            nonlocal non_transient_calls
            non_transient_calls += 1
            raise ValueError("invalid argument 400")

        with (
            patch("rag.core.llm.text_generation.time.sleep") as mock_sleep,
            self.assertRaises(ValueError),
        ):
            _call_with_retry(invalid, max_retries=2, base_delay=0.5)
        self.assertEqual(non_transient_calls, 1)
        self.assertEqual(mock_sleep.call_count, 0)

        fake_genai = ModuleType("google.genai")
        fake_genai.types = SimpleNamespace(
            HttpOptions=lambda **kwargs: kwargs,
            GenerateContentConfig=lambda **kwargs: kwargs,
        )
        fake_models = MagicMock()
        fake_models.generate_content.side_effect = [
            RuntimeError("503 UNAVAILABLE"),
            SimpleNamespace(text="Tra loi thanh cong"),
        ]
        fake_genai.Client = MagicMock(return_value=SimpleNamespace(models=fake_models))
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai
        with (
            patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}),
            patch("rag.core.llm.text_generation.time.sleep"),
        ):
            gem = GeminiTextGenerator(model="gemini-3.5-flash-lite", api_key="k", max_retries=2)
            self.assertEqual(gem.generate("hi", max_tokens=10, timeout_seconds=5.0), "Tra loi thanh cong")

    def test_extract_policy_metadata_chunking_and_embedding_payload(self) -> None:
        vn_blocks = [
            ContentBlock(
                raw_text="Chính sách hoàn trả hàng hóa ShopViet",
                block_type=BlockType.HEADING,
                level=1,
                hierarchical_path="Chính sách hoàn trả hàng hóa ShopViet",
            ),
            ContentBlock(
                raw_text="Mã chính sách: CS-27 | Phiên bản 2.0 | Trạng thái: Đang áp dụng",
                block_type=BlockType.PARAGRAPH,
                hierarchical_path="Chính sách hoàn trả hàng hóa ShopViet",
            ),
            ContentBlock(
                raw_text="Áp dụng cho đơn hàng hàng hóa thông thường mua trên sàn ShopViet.",
                block_type=BlockType.PARAGRAPH,
                hierarchical_path="Chính sách hoàn trả hàng hóa ShopViet",
            ),
            ContentBlock(
                raw_text="2. Thoi han",
                block_type=BlockType.HEADING,
                level=2,
                hierarchical_path="Chính sách hoàn trả hàng hóa ShopViet",
            ),
            ContentBlock(
                raw_text="Khach hang duoc yeu cau hoan tra trong 15 ngay.",
                block_type=BlockType.PARAGRAPH,
                hierarchical_path="Chính sách hoàn trả hàng hóa ShopViet > 2. Thoi han",
            ),
        ]
        meta_dict = extract_policy_metadata(
            vn_blocks,
            source_name="28_shopviet_hang_hoa_v2.pdf",
        )
        self.assertEqual(meta_dict["policy_code"], "CS-27")
        self.assertEqual(meta_dict["version_label"], "v2")
        self.assertEqual(meta_dict["effective_status"], "Đang áp dụng")
        self.assertIn("Áp dụng cho", meta_dict["scope_summary"])

        cleaned = Cleaned_Document(
            metadata=DocumentMetadata(
                doc_id="doc-28",
                source="28_shopviet_hang_hoa_v2.pdf",
                merchant_id="shopviet_default",
                file_type="pdf",
                **meta_dict,
            ),
            blocks=vn_blocks,
        )
        chunked = DocumentChunker(max_chunk_size=80, overlap=10).run(cleaned)
        last_chunk = chunked.blocks[-1]
        self.assertEqual(last_chunk.raw_text, "Khach hang duoc yeu cau hoan tra trong 15 ngay.")
        self.assertIn("[Chính sách: CS-27 | Chính sách hoàn trả hàng hóa ShopViet | Phiên bản: v2 | Trạng thái: Đang áp dụng]", last_chunk.contextualized_text)
        self.assertIn("Phạm vi: Áp dụng cho", last_chunk.contextualized_text)

        embedded = Sentence_transformer(model_instance=_FakeEncoder()).run(chunked)
        payload = embedded.block_embedding[-1].payload
        self.assertEqual(payload["source_name"], "28_shopviet_hang_hoa_v2.pdf")
        self.assertEqual(payload["policy_code"], "CS-27")
        self.assertEqual(payload["version_label"], "v2")

        # Legacy documents without policy metadata retain old contextualized format.
        plain_doc = Cleaned_Document(
            metadata=DocumentMetadata(doc_id="doc-plain", source="plain.md", file_type="md"),
            blocks=[ContentBlock(raw_text="Only content", hierarchical_path="Heading")],
        )
        plain_chunked = DocumentChunker(max_chunk_size=1000, overlap=100).run(plain_doc)
        self.assertEqual(plain_chunked.blocks[0].contextualized_text, "Heading\nOnly content")

    def test_elasticsearch_multifield_search_boosts_code_and_version(self) -> None:
        client = _FakeEsClient()
        index = ElasticsearchKeywordIndex(
            client=client,
            tokenizer=VietnameseTokenizer(tokenize=lambda t: t.lower()),
        )
        index.search(
            "So sanh CS-27 v2 va hang hoa",
            published_versions={"doc-1": 1},
            merchant_id="shopviet_default",
        )
        query_dsl = client.search_calls[0]["query"]
        should_clauses = query_dsl["bool"]["should"]
        fields = should_clauses[0]["multi_match"]["fields"]
        self.assertIn("doc_title^2.5", fields)
        self.assertIn("scope_summary^1.5", fields)
        self.assertEqual(should_clauses[1]["terms"]["policy_code"], ["CS-27"])
        self.assertEqual(should_clauses[2]["terms"]["version_label"], ["v2"])

    def test_graphrag_multivalue_provenance_linker_and_neo4j_hybrid_query(self) -> None:
        qu = QueryUnderstanding(
            products=["ve may bay", "VE MAY BAY"],
            product_categories=[ProductCategory.FLIGHT_TICKET, ProductCategory.FLIGHT_TICKET],
            conditions=["no-show"],
        )
        self.assertEqual(qu.products, ["ve may bay"])
        self.assertEqual(qu.product_categories, [ProductCategory.FLIGHT_TICKET])
        self.assertEqual(qu.conditions, ["no-show"])

        singular_extractor = GraphExtractor(
            generator=_FakeGenerator(
                json.dumps(
                    {
                        "product": "ve may bay",
                        "product_category": "flight_ticket",
                        "condition": "no-show",
                    }
                )
            )
        )
        singular_q = singular_extractor.extract_query("Ve may bay no-show")
        self.assertEqual(singular_q.products, ["ve may bay"])
        self.assertEqual(singular_q.product_categories, [ProductCategory.FLIGHT_TICKET])
        self.assertEqual(singular_q.conditions, ["no-show"])

        extractor = GraphExtractor(
            generator=_FakeGenerator(
                json.dumps(
                    {
                        "products": ["ve may bay", "thiet bi dien tu"],
                        "product_categories": ["flight_ticket", "unknown_category"],
                        "conditions": ["no-show"],
                        "rule_types": ["refund"],
                        "return_reasons": [],
                        "include_exclusions": True,
                        "policy_codes": ["cs05"],
                        "version_hint": "2.0",
                    }
                )
            )
        )
        extracted_q = extractor.extract_query("Ngoai le ve may bay va dien tu v2")
        self.assertEqual(extracted_q.product_categories, [ProductCategory.FLIGHT_TICKET])
        self.assertEqual(extracted_q.policy_codes, ["CS-05"])
        self.assertEqual(extracted_q.version_hint, "v2")
        self.assertTrue(extracted_q.include_exclusions)

        normalizer = GraphNormalizer()
        ext = ExtractionResult(
            chunk_id="c-1",
            rules=[
                PolicyRule(
                    id="",
                    product="hang hoa",
                    condition="do vo",
                    action="hoan 100%",
                    source_chunk_id="c-1",
                )
            ],
        )
        n_v1 = normalizer.normalize(
            ext,
            doc_metadata=DocumentMetadata(
                doc_id="doc-v1",
                source="27_shopviet_hang_hoa_v1.pdf",
                file_type="pdf",
                policy_code="CS-27",
                doc_title="ShopViet",
                version_label="v1",
            ),
            version_number=1,
            chunk_text="Xem them CS-34 khi khieu nai.",
        )
        n_v2 = normalizer.normalize(
            ext,
            doc_metadata=DocumentMetadata(
                doc_id="doc-v2",
                source="28_shopviet_hang_hoa_v2.pdf",
                file_type="pdf",
                policy_code="CS-27",
                doc_title="ShopViet",
                version_label="v2",
            ),
            version_number=1,
            chunk_text="",
        )
        self.assertNotEqual(n_v1.rules[0].id, n_v2.rules[0].id)
        self.assertEqual(n_v1.rules[0].referenced_policy_codes, ["CS-34"])
        self.assertIn("[CS-27 | ShopViet | v1]", n_v1.rules[0].rule_summary)
        self.assertEqual(RuleLinker().link(n_v2.rules[0], [n_v1.rules[0]]).decision, "NEW")

        class _FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def run(self, query, **params):
                del params
                if "CALL db.index.vector.queryNodes" in query:
                    return [
                        {
                            "rule": {
                                "id": "r-vec",
                                "merchant_id": "shopviet_default",
                                "doc_id": "doc-2",
                                "version_number": 1,
                                "source_name": "33_kenh.pdf",
                                "embedding": [0.1],
                                "requirements_text": "",
                            },
                            "chunk_ids": ["c-33-6"],
                            "evidence_text": [],
                            "score": 0.9,
                        }
                    ]
                return []

        repo = Neo4jGraphRepository(
            uri="bolt://localhost:7687",
            username="neo4j",
            password="pw",
            driver=SimpleNamespace(session=lambda: _FakeSession(), close=lambda: None),
        )
        hits = repo.query_policy_rules(
            QueryUnderstanding(raw_query="the da dong"),
            merchant_id="shopviet_default",
            published_versions={"doc-2": 1},
            query_vector=[0.1, 0.2],
            limit=5,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].rule.source_name, "33_kenh.pdf")

    def test_query_decomposer_classifier_qdrant_neighbors_and_concise_prompt(self) -> None:
        # Classifier catches Q61 and Q75 multi-aspect cues.
        classifier = QueryClassifier()
        q61 = classifier.classify("Thẻ thanh toán ban đầu đã đóng, còn voucher đã dùng hết hạn.")
        q75 = classifier.classify("Đơn đồ gia dụng lỗi 1.800.000 VND: cần bằng chứng gì và gửi ở đâu?")
        q30 = classifier.classify("Theo chính sách hoàn trả hàng hoá thương mại điện tử, thuê bao SaaS và giao đồ ăn, trường hợp nào duyệt tự động?")
        q76 = classifier.classify("Thời hạn yêu cầu của hàng hóa v2, thời trang và khóa học video tính từ mốc nào và dài bao lâu?")
        q96 = classifier.classify("Đồng kiểm khác yêu cầu trả hàng sau khi nhận ra sao, và nếu hàng hỏng sau đó thì bảo hành có thay cho hoàn tiền không?")
        q100 = classifier.classify("Phí tự gửi hàng hoàn theo CS-28 phiên bản 2 có thể nhận dưới dạng Xu không, và Xu đó dùng được như thế nào?")
        self.assertIn("MultiDoc", q61.status_worthy)
        self.assertIn("MultiDoc", q75.status_worthy)
        self.assertIn("MultiDoc", q30.status_worthy)
        self.assertIn("GraphRag", q30.status_worthy)
        self.assertIn("MultiDoc", q76.status_worthy)
        self.assertIn("MultiDoc", q96.status_worthy)
        self.assertIn("MultiDoc", q100.status_worthy)
        self.assertIn("GraphRag", q100.status_worthy)

        llm_gen = _FakeGenerator('{"status_worthy": ["MultiDoc"]}')
        QueryClassifier(generator=llm_gen).classify("So sanh chinh sach")
        self.assertIn("Known policy catalog:", llm_gen.prompts[0])
        self.assertIn("CS-38", llm_gen.prompts[0])

        with tempfile.TemporaryDirectory() as tmp_dir:
            custom_domains = Path(tmp_dir) / "routing_domains.json"
            custom_domains.write_text(
                json.dumps(
                    {
                        "domains": [
                            {
                                "id": "pet",
                                "label": "Thu cung (CS-41)",
                                "group": "industry",
                                "patterns": [r"\bthú\s+cưng\b"],
                            },
                            {
                                "id": "voucher_xu",
                                "label": "ShopViet Xu (CS-38)",
                                "group": "cross_cutting",
                                "patterns": [r"\bxu\b"],
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            custom_gen = _FakeGenerator('{"status_worthy": ["MultiDoc"]}')
            custom_res = QueryClassifier(
                generator=custom_gen,
                routing_domains_path=custom_domains,
            ).classify("Thú cưng có hoàn bằng Xu không?")
            self.assertIn("MultiDoc", custom_res.status_worthy)
            self.assertIn("GraphRag", custom_res.status_worthy)
            self.assertIn("Thu cung (CS-41)", custom_gen.prompts[0])
            self.assertNotIn("CS-01", custom_gen.prompts[0])

        # Decomposer keeps split branches via union coverage instead of rejecting v1 vs v2 split.
        rewriter = LLMQueryRewriter(
            _FakeGenerator(
                json.dumps(
                    [
                        "hang hoa loi 2.500.000 VND quy dinh video va duyet v1",
                        "hang hoa loi 2.500.000 VND quy dinh video va duyet v2",
                    ]
                )
            )
        )
        subs = rewriter.decompose("So sanh video va duyet don loi 2.500.000 VND giua v1 va v2")
        self.assertEqual(len(subs), 2)

        # QdrantDB.get_doc_chunks returns sorted hits.
        client = MagicMock()
        client.scroll.return_value = (
            [
                SimpleNamespace(
                    id="p-6",
                    payload={
                        "doc_id": "doc-35",
                        "version": 1,
                        "chunk_id": "c-6",
                        "chunk_index": 5,
                        "text": "gui qua ung dung ShopViet",
                        "merchant_id": "shopviet_default",
                    },
                ),
                SimpleNamespace(
                    id="p-4",
                    payload={
                        "doc_id": "doc-35",
                        "version": 1,
                        "chunk_id": "c-4",
                        "chunk_index": 3,
                        "text": "tieu chuan chung cu",
                        "merchant_id": "shopviet_default",
                    },
                ),
            ],
            None,
        )
        models = SimpleNamespace(
            Filter=lambda **kw: kw,
            FieldCondition=lambda **kw: kw,
            MatchValue=lambda **kw: kw,
            MatchAny=lambda **kw: kw,
        )
        pkg = ModuleType("qdrant_client")
        http_pkg = ModuleType("qdrant_client.http")
        http_pkg.models = models
        pkg.http = http_pkg
        with patch.dict(sys.modules, {"qdrant_client": pkg, "qdrant_client.http": http_pkg}):
            qdb = QdrantDB(client=client)
            doc_hits = qdb.get_doc_chunks(
                "doc-35",
                version=1,
                chunk_indices=[5, 3],
                merchant_id="shopviet_default",
            )
        self.assertEqual([h.chunk_index for h in doc_hits], [3, 5])

        # Pipeline budgeted subquery rerank merge + neighbor expansion.
        h_a = SearchHit(doc_id="doc-a", version=1, chunk_id="a1", chunk_index=1, text="A1", score=0.9, metadata={"merchant_id": "m"})
        h_a_neighbor = SearchHit(doc_id="doc-a", version=1, chunk_id="a2", chunk_index=2, text="A2", score=0.5, metadata={"merchant_id": "m"})
        h_b = SearchHit(doc_id="doc-b", version=1, chunk_id="b1", chunk_index=4, text="B1", score=0.8, metadata={"merchant_id": "m"})
        h_noise = SearchHit(doc_id="doc-c", version=1, chunk_id="c9", chunk_index=6, text="Noise", score=0.7, metadata={"merchant_id": "m"})

        class _StubKw:
            def search(self, q, *, limit=20, published_versions=None, merchant_id):
                del published_versions, merchant_id, limit
                return [h_b] if "sub2" in q else [h_a, h_noise]

        class _StubVec:
            def search(self, v, *, published_versions, merchant_id, limit=20):
                del v, published_versions, merchant_id, limit
                return [h_a, h_b, h_noise]

            def get_doc_chunks(self, doc_id, *, version, chunk_indices, merchant_id):
                del version, merchant_id
                if doc_id == "doc-a" and 2 in chunk_indices:
                    return [h_a_neighbor]
                return []

        class _StubRerank:
            def __init__(self) -> None:
                self.pairs_total = 0

            def score(self, q, hits):
                self.pairs_total += len(hits)
                if "sub2" in q:
                    return [3.0 if h.chunk_id == "b1" else -2.0 for h in hits]
                return [3.5 if h.chunk_id == "a1" else -1.5 for h in hits]

        class _StubRewriter:
            def rewrite(self, query, *, max_queries=2, history=None):
                del max_queries, history
                return []

            def decompose(self, query, *, max_subqueries=3):
                del query, max_subqueries
                return ["sub1", "sub2"]

        class _StubClassifier:
            def classify(self, query, *, history=None):
                del history
                base = query if isinstance(query, Query) else Query(query=query)
                return base.model_copy(update={"status_worthy": ["MultiDoc"]})

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "doc-a": {"version": 1, "merchant_id": "m"},
                        "doc-b": {"version": 1, "merchant_id": "m"},
                        "doc-c": {"version": 1, "merchant_id": "m"},
                    }
                ),
                encoding="utf-8",
            )
            reranker = _StubRerank()
            pipeline = RetrievalPipeline(
                hybrid_search=HybridSearch(vector_backend=_StubVec(), keyword_backend=_StubKw()),
                vector_backend=_StubVec(),
                query_encoder=SimpleNamespace(encode=lambda q: [0.1, 0.2]),
                manifest_path=manifest,
                query_rewriter=_StubRewriter(),
                reranker=reranker,
                query_classifier=_StubClassifier(),
                enable_query_rewriting=True,
                enable_reranker=True,
                max_chunks_per_doc=2,
            )
            try:
                res = pipeline.retrieve("So sanh sub1 va sub2", merchant_id="m", limit=3)
            finally:
                pipeline.close()
        got_ids = [r.hit.chunk_id for r in res.rag_doc]
        self.assertIn("a1", got_ids)
        self.assertIn("b1", got_ids)
        self.assertIn("a2", got_ids)
        self.assertNotIn("c9", got_ids)

        # Prompt provenance & concise answer rules.
        fake_res = RetrieveResult(
            rag_doc=[
                RetrievalResult(
                    hit=SearchHit(
                        doc_id="doc-01",
                        version=1,
                        chunk_id="cid-1",
                        chunk_index=4,
                        text="Noi dung",
                        score=0.9,
                        metadata={"policy_code": "CS-01", "version_label": "v1"},
                    ),
                    score=0.9,
                    keyword_score=None,
                    vector_score=0.9,
                )
            ],
            graph_doc=[
                QueryResult(
                    rule_id="r1",
                    rule=PolicyRule(
                        id="r1",
                        source_name="01_thuong_mai_dien_tu_hang_hoa.pdf",
                        policy_code="CS-01",
                        version_label="v1",
                        source_chunks=["cid-1"],
                    ),
                    evidence=GraphEvidence(rule_id="r1", source_chunks=["cid-1"]),
                    score=0.9,
                )
            ],
        )
        ctx, rag_src, graph_src = _retrieval_context(
            fake_res,
            doc_sources={"doc-01": "01_thuong_mai_dien_tu_hang_hoa.pdf"},
        )
        self.assertIn("source_file=01_thuong_mai_dien_tu_hang_hoa.pdf", ctx)
        self.assertIn("policy_code=CS-01", ctx)
        self.assertEqual(rag_src[0]["source_name"], "01_thuong_mai_dien_tu_hang_hoa.pdf")
        self.assertEqual(graph_src[0]["source_files"], ["01_thuong_mai_dien_tu_hang_hoa.pdf"])

        gen = _FakeGenerator("answer")
        from rag.retrieval.config import RetrievalSettings

        _generate_answer(gen, "Thoi han?", ctx, RetrievalSettings())
        self.assertIn("ngắn gọn, súc tích", gen.prompts[0])
        self.assertIn("effective_status", gen.prompts[0])
        self.assertIn("Hết hiệu lực", gen.prompts[0])
        self.assertIn("Theo kết quả", gen.prompts[0])
        self.assertIn("hệ quả hoặc mức leo thang", gen.prompts[0])
        self.assertIn("số tiền VND cụ thể", gen.prompts[0])
        self.assertIn("Đọc hết tất cả các đoạn", gen.prompts[0])
        self.assertNotIn("(mức hoàn, chứng cứ, phí, thời gian xử lý, cách duyệt, ngoại lệ nếu có)", gen.prompts[0])

    def test_issue1_skips_page_headers_and_finds_deep_scope_summary(self) -> None:
        blocks = [
            ContentBlock(raw_text="CS-35 - phiên bản 1.0", block_type=BlockType.HEADING, level=1),
            ContentBlock(raw_text="Trang 1", block_type=BlockType.HEADING, level=1),
            ContentBlock(
                raw_text="Quy định chung về luồng duyệt và tiêu chuẩn chứng cứ hoàn trả",
                block_type=BlockType.HEADING,
                level=1,
            ),
            ContentBlock(
                raw_text="Mã chính sách: CS-35 | Merchant ID: shopviet_default | Phiên bản 1.0 | Trạng thái: Đang áp dụng",
                block_type=BlockType.PARAGRAPH,
            ),
            *[
                ContentBlock(raw_text=f"Intro block {idx}", block_type=BlockType.PARAGRAPH)
                for idx in range(5)
            ],
            ContentBlock(
                raw_text="• Áp dụng cho mọi yêu cầu hoàn trả trên sàn ShopViet khi không có quy định riêng.",
                block_type=BlockType.LIST,
            ),
        ]
        meta = extract_policy_metadata(blocks, source_name="35_quy_dinh_chung_cu.pdf")
        self.assertEqual(meta["policy_code"], "CS-35")
        self.assertEqual(
            meta["doc_title"],
            "Quy định chung về luồng duyệt và tiêu chuẩn chứng cứ hoàn trả",
        )
        self.assertEqual(meta["version_label"], "v1")
        self.assertIn("Áp dụng cho mọi yêu cầu hoàn trả", meta["scope_summary"])

    def test_issue2_neo4j_guards_missing_merchant_and_links_forward_references(self) -> None:
        from rag.core.schemas.graphrag_schemas import GraphChunk, GraphSyncPayload

        queries: list[tuple[str, dict]] = []

        class _RecordingSession:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def execute_write(self, callback, data):
                return callback(self, data)

            def run(self, query, **params):
                queries.append((query, params))
                return SimpleNamespace(consume=lambda: None)

        repo = Neo4jGraphRepository(
            uri="bolt://localhost:7687",
            username="neo4j",
            password="pw",
            driver=SimpleNamespace(session=lambda: _RecordingSession(), close=lambda: None),
        )

        # Missing merchant_id must not create PolicyDocument with "None:doc-1".
        legacy_payload = GraphSyncPayload(
            chunk=GraphChunk(
                chunk_id="c-legacy",
                doc_id="doc-1",
                merchant_id=None,
                version_number=1,
                raw_text="text",
            ),
            extraction=ExtractionResult(
                chunk_id="c-legacy",
                rules=[PolicyRule(id="r-legacy", policy_code="CS-34", source_chunks=["c-legacy"])],
            ),
        )
        repo.upsert(legacy_payload)
        self.assertFalse(any("PolicyDocument" in q for q, _ in queries))

        # Ingesting CS-34 after CS-33 must emit reverse-link Cypher for forward references.
        queries.clear()
        cs34_payload = GraphSyncPayload(
            chunk=GraphChunk(
                chunk_id="c-34",
                doc_id="doc-34",
                merchant_id="shopviet_default",
                version_number=1,
                raw_text="text",
            ),
            extraction=ExtractionResult(
                chunk_id="c-34",
                rules=[
                    PolicyRule(
                        id="r-34",
                        merchant_id="shopviet_default",
                        doc_id="doc-34",
                        policy_code="CS-34",
                        source_chunks=["c-34"],
                    )
                ],
            ),
        )
        repo.upsert(cs34_payload)
        self.assertTrue(
            any(
                "referenced_policy_codes" in q and "MERGE (src)-[:REFERENCES]->(doc)" in q
                for q, _ in queries
            )
        )

    def test_issue3_decomposed_rerank_batches_pairs_and_includes_graph_chunks(self) -> None:
        h_a = SearchHit(doc_id="doc-a", version=1, chunk_id="a1", chunk_index=1, text="A1", score=0.9, metadata={"merchant_id": "m"})
        h_b = SearchHit(doc_id="doc-b", version=1, chunk_id="b1", chunk_index=1, text="B1", score=0.8, metadata={"merchant_id": "m"})
        h_graph = SearchHit(doc_id="doc-g", version=1, chunk_id="g1", chunk_index=2, text="Graph Flight Rule", score=0.7, metadata={"merchant_id": "m"})

        class _StubKw:
            def search(self, q, *, limit=20, published_versions=None, merchant_id):
                del q, limit, published_versions, merchant_id
                return [h_a, h_b]

        class _StubVec:
            def search(self, v, *, published_versions, merchant_id, limit=20):
                del v, published_versions, merchant_id, limit
                return [h_a, h_b]

            def get_by_chunk_ids(self, chunk_ids, *, published_versions, merchant_id):
                del published_versions, merchant_id
                return [h_graph] if "g1" in chunk_ids else []

        class _BatchReranker:
            def __init__(self) -> None:
                self.batch_calls = 0
                self.seen_pairs: list[tuple[str, str]] = []

            def score(self, query, hits):
                raise AssertionError("Expected batched score_pairs to be used")

            def score_pairs(self, pairs):
                self.batch_calls += 1
                self.seen_pairs = [(q, hit.chunk_id) for q, hit in pairs]
                return [5.0 if hit.chunk_id == "g1" and "sub2" in q else 1.0 for q, hit in pairs]

        class _StubRewriter:
            def rewrite(self, query, *, max_queries=2, history=None):
                del query, max_queries, history
                return []

            def decompose(self, query, *, max_subqueries=3):
                del query, max_subqueries
                return ["sub1", "sub2"]

        class _StubClassifier:
            def classify(self, query, *, history=None):
                del history
                base = query if isinstance(query, Query) else Query(query=query)
                return base.model_copy(update={"status_worthy": ["GraphRag", "MultiDoc"]})

        class _StubGraphRepo:
            def query_policy_rules(self, graph_query, *, merchant_id, limit=10):
                del graph_query, limit
                return [
                    QueryResult(
                        rule_id="rg",
                        rule=PolicyRule(id="rg", merchant_id=merchant_id, source_chunks=["g1"]),
                        evidence=GraphEvidence(rule_id="rg", source_chunks=["g1"]),
                        score=0.95,
                    )
                ]

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "doc-a": {"version": 1, "merchant_id": "m"},
                        "doc-b": {"version": 1, "merchant_id": "m"},
                        "doc-g": {"version": 1, "merchant_id": "m"},
                    }
                ),
                encoding="utf-8",
            )
            reranker = _BatchReranker()
            pipeline = RetrievalPipeline(
                hybrid_search=HybridSearch(vector_backend=_StubVec(), keyword_backend=_StubKw()),
                vector_backend=_StubVec(),
                query_encoder=SimpleNamespace(encode=lambda q: [0.1, 0.2]),
                manifest_path=manifest,
                query_rewriter=_StubRewriter(),
                reranker=reranker,
                query_classifier=_StubClassifier(),
                graph_repository=_StubGraphRepo(),
                graph_extractor=SimpleNamespace(extract_query=lambda q: QueryUnderstanding(raw_query=q)),
                enable_query_rewriting=True,
                enable_reranker=True,
                enable_graph_chunk_fusion=True,
                enable_neighbor_expansion=False,
            )
            try:
                res = pipeline.retrieve("So sanh sub1 va sub2", merchant_id="m", limit=3)
            finally:
                pipeline.close()
        self.assertEqual(reranker.batch_calls, 1)
        self.assertIn(("sub2", "g1"), reranker.seen_pairs)
        got_ids = [r.hit.chunk_id for r in res.rag_doc]
        self.assertIn("g1", got_ids)
        g1_result = next(r for r in res.rag_doc if r.hit.chunk_id == "g1")
        self.assertEqual(g1_result.rerank_score, 5.0)

    def test_query_rewriter_ignores_vietnamese_lowercase_words_as_acronyms(self) -> None:
        q15_subs = [
            "Thời hạn yêu cầu đổi trả hàng hoá thương mại điện tử",
            "Thời hạn yêu cầu đổi trả ngành Thời trang",
            "Thời hạn hoàn tiền Khóa học video",
        ]
        decomposer = LLMQueryRewriter(_FakeGenerator(json.dumps(q15_subs)))
        subs = decomposer.decompose(
            "Thời hạn tiêu chuẩn để yêu cầu đổi trả/hoàn tiền giữa các ngành hàng: "
            "Hàng hoá thương mại điện tử, Thời trang, và Khóa học video khác nhau như thế nào?"
        )
        self.assertEqual(subs, q15_subs)

        q28_subs = [
            "Ngoại lệ từ chối hoàn tiền 0% hàng hóa thương mại điện tử",
            "Ngoại lệ từ chối hoàn tiền 0% thiết bị điện tử",
            "Ngoại lệ từ chối hoàn tiền 0% vé máy bay",
        ]
        decomposer_ecomm = LLMQueryRewriter(_FakeGenerator(json.dumps(q28_subs)))
        subs_28 = decomposer_ecomm.decompose(
            "Liệt kê ngoại lệ hoàn 0% đối với: Hàng hóa E-commerce, Thiết bị điện tử, và Vé máy bay?"
        )
        self.assertEqual(subs_28, q28_subs)

        rewriter = LLMQueryRewriter(
            _FakeGenerator(
                json.dumps(
                    [
                        "Thủ tục hoàn tiền CS-05 tại Hà Nội bằng VND",
                        "Thủ tục hoàn tiền tại Hà Nội bằng VND",
                    ]
                )
            )
        )
        rewrites = rewriter.rewrite("Quy định CS-05 để ở lại Hà Nội hoàn VND")
        self.assertEqual(rewrites, ["Thủ tục hoàn tiền CS-05 tại Hà Nội bằng VND"])


if __name__ == "__main__":
    unittest.main()
