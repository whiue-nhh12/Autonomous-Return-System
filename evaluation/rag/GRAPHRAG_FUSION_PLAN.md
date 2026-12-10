# Kế hoạch triển khai Tri-way Hybrid Retrieval (Graph-to-Chunk Fusion + Song song hóa)

Tài liệu mô tả kế hoạch nối nhánh **GraphRAG (Neo4j)** vào tầng **Hybrid Retrieval + Reranker** để GraphRAG vừa giữ nguyên `graph_doc` (`PolicyRule` có cấu trúc) cho LLM, vừa trực tiếp kéo thêm các `source_chunks` còn thiếu vào `rag_doc` mà **không làm tăng độ trễ**.

---

## 1. Bối cảnh & Vấn đề hiện tại

- Ở [rag/retrieval/pipeline.py](../../rag/retrieval/pipeline.py) (`RetrievalPipeline.retrieve()`):
  1. `rag_results` (Qdrant + Elasticsearch + RRF + Reranker) và `graph_results` (Neo4j) đang chạy **tuần tự và tách biệt hoàn toàn**, sau đó đóng gói riêng vào `RetrieveResult(graph_doc=graph_results, rag_doc=rag_results)`.
  2. `source_chunks` / `source_chunk_id` trong mỗi `PolicyRule` của `graph_results` **chưa được dùng** để bổ sung ứng viên hoặc boost cho `rag_results`.
  3. Kết quả thực nghiệm trên bộ mini 30 câu ([comparison_mini.md](./comparison_mini.md)): **M3 (`graph_rag=ON`)** cho chỉ số Retrieval trùng khớp **100%** với **M2 (`graph_rag=OFF`)** (`Chunk Hit@5 = 86.7%`, `Recall@5 = 57.6%`, `Chunk Hit@10 = 93.3%`).

---

## 2. Kiến trúc mục tiêu (Mức 3 — Kết hợp Tri-way Retrieval & Structured Graph Context)

```text
                        ┌─▶ Vector (Qdrant) + HyDE ────────┐
Query ─▶ Classify ──────┼─▶ BM25 (Elasticsearch) ──────────┼─▶ 3-way RRF ─▶ Reranker ─▶ Top-K rag_doc ──┐
                        └─▶ GraphExtractor + Neo4j ────────┤       (cand=20)                              ├─▶ LLM
                             ├─ source_chunks ─▶ Batch Get ┘                                              │
                             └─ PolicyRule + evidence ─────────────────────────────▶ graph_doc (giữ nguyên)┘
```

### Nguyên tắc thiết kế
1. **Không gian lận Top-K:** Chunk từ Graph cạnh tranh công bằng trong cùng phễu `rerank_candidate_count` (`20`) và cùng giới hạn đầu ra `limit` (`5` hoặc `10`).
2. **An toàn với nhiễu (Noise-safe):** Mọi chunk mới do Graph kéo về đều đi qua **Cross-Encoder Reranker (`bge-reranker-v2-m3`)** chấm lại theo câu hỏi gốc — chunk đúng sẽ được đẩy lên Top-K, chunk nhiễu tự bị đẩy xuống.
3. **Đảm bảo tenant & version isolation:** Khi fetch chunk theo `chunk_id` từ Qdrant/ES, **bắt buộc** lọc đúng `merchant_id` và `published_versions` (không bao giờ kéo nhầm bản đã retire hoặc của merchant khác).
4. **Không tăng độ trễ:** Chạy `graph_extractor + Neo4j` **song song** với nhánh `Vector + BM25 + HyDE` trước khi vào Reranker; chỉ batch-fetch các `chunk_id` chưa có sẵn trong kết quả Qdrant/ES (~5–20ms).

---

## 3. Các bước triển khai chi tiết

### Bước 1 — Bổ sung batch-fetch chunk theo `chunk_id` (lọc `merchant_id` + `published_versions`)
- **File:** [rag/vector_db/qdrant_db.py](../../rag/vector_db/qdrant_db.py) *(hoặc [rag/search/elasticsearch_index.py](../../rag/search/elasticsearch_index.py))* và protocol `VectorSearchBackend` trong [rag/retrieval/hybrid_search.py](../../rag/retrieval/hybrid_search.py).
- **Công việc:**
  - Thêm hàm tùy chọn `get_by_chunk_ids(chunk_ids: Sequence[str], *, published_versions: dict[str, int], merchant_id: str) -> list[SearchHit]`.
  - Dùng `client.retrieve(collection_name=..., ids=..., with_payload=True, with_vectors=False)` trên Qdrant (hoặc `mget` trên ES), lọc chặt:
    - `payload.merchant_id == merchant_id`
    - `payload.version == published_versions.get(payload.doc_id)`
  - Bảo toàn thứ tự ưu tiên theo `chunk_ids` đầu vào (từ điểm `graph_results` cao xuống thấp).

### Bước 2 — Trích danh sách `source_chunks` có thứ hạng từ `graph_results`
- **File:** [rag/retrieval/pipeline.py](../../rag/retrieval/pipeline.py)
- **Công việc:**
  - Viết helper `_extract_graph_chunk_ids(graph_results, *, max_ids: int)` duyệt `graph_results` theo thứ tự `score` giảm dần, gom `rule.source_chunks` và `rule.source_chunk_id`, khử trùng giữ thứ tự.
  - Chỉ fetch các `chunk_id` **chưa có** trong tập kết quả `Vector + BM25` hiện tại để tiết kiệm I/O.

### Bước 3 — Song song hóa nhánh Graph & 3-way RRF trước Reranker
- **File:** [rag/retrieval/pipeline.py](../../rag/retrieval/pipeline.py), [rag/retrieval/config.py](../../rag/retrieval/config.py), [rag/retrieval/factory.py](../../rag/retrieval/factory.py)
- **Công việc:**
  - Thêm cấu hình tùy chọn trong `RetrievalSettings` (`rag/retrieval/config.py`):
    - `enable_graph_chunk_fusion: bool = True` *(bật/tắt để A/B test sạch)*
    - `graph_rrf_weight: float = Field(default=0.75, ge=0.0)` *(trọng số nhánh Graph trong 3-way RRF)*
  - Trong `RetrievalPipeline.retrieve()`:
    - Khi `"GraphRag" in query_model.status_worthy` và `self.graph_repository is not None`:
      - Chạy **song song** (`ThreadPoolExecutor`, copy `contextvars` như `HybridSearch`):
        - Luồng A: chuẩn bị ứng viên `Vector + BM25` (+ `Rewrite`/`HyDE` nếu bật).
        - Luồng B: `graph_extractor.extract_query(...)` + `graph_repository.query_policy_rules(...)`.
      - Hợp nhất danh sách chunk từ Luồng B vào RRF với trọng số `graph_rrf_weight` (trước khi cắt `rerank_candidate_count` và chạy Reranker + `max_chunks_per_doc`).
      - Nếu nhánh Graph lỗi hoặc timeout $\rightarrow$ fallback êm về `Vector + BM25` thuần (không làm fail query).
    - Vẫn trả đầy đủ `RetrieveResult(graph_doc=graph_results, rag_doc=rag_results, score=...)`.

### Bước 4 — Bổ sung chẩn đoán Graph trong `evaluation/` (không đổi công thức chấm điểm gốc)
- **File:** [evaluation/rag/metrics.py](../../evaluation/rag/metrics.py), [evaluation/rag/runner.py](../../evaluation/rag/runner.py)
- **Công việc:**
  - Giữ nguyên công thức `Hit@K / Recall@K / Precision@K / MRR@K / NDCG@K` trên `rag_documents` để so sánh công bằng **M4 vs M3**.
  - Ghi thêm thống kê phụ vào report JSON (và 1 dòng tóm tắt trên terminal):
    - `graph_hit_queries`: số câu hỏi Neo4j trả về ít nhất 1 `PolicyRule`.
    - `graph_source_chunk_recall`: tỷ lệ `expected_chunks` xuất hiện trong `graph_documents[*].rule.source_chunks`.
    - `graph_contributed_chunks`: số chunk mới từ Graph lọt vào Top-K `rag_documents`.

---

## 4. Kế hoạch kiểm chứng & tiêu chí đạt (Acceptance Criteria)

### A. Unit tests (`ruff check` + `pytest -B`)
- Test `get_by_chunk_ids`: lọc đúng `merchant_id` và `published_versions`, từ chối chunk đã retire hoặc khác tenant.
- Test 3-way RRF: chunk từ Graph có mặt ở tập ứng viên trước Reranker, giữ đúng `limit` và `max_chunks_per_doc`.
- Test fallback: khi `graph_extractor` hoặc Neo4j lỗi, `retrieve()` vẫn trả đủ `rag_doc` bình thường.

### B. A/B Benchmark chuẩn trên bộ Mini (`30` câu — [golden_dataset_mini.json](./golden_dataset_mini.json))
Cố định toàn bộ biến kiểm soát (`cand=20`, `timeout=60`, `max_per_doc=3`, `reranker=on`, `--with-graph`), chỉ đổi đúng 1 biến `RETRIEVAL_ENABLE_GRAPH_CHUNK_FUSION`:
- **M3 (Baseline — `fusion=false`):** `Chunk Hit@5 = 86.7%`, `Recall@5 = 57.6%`, `Hit@10 = 93.3%`, `Recall@10 = 68.7%`, `Doc Hit@10 = 100.0%`.
- **M4 (Target — `fusion=true`):**
  - `Chunk Recall@5` và `Chunk Recall@10` **tăng** (hoặc cứu thêm câu khó như `Q52`, `Q95`, `Multi-Doc`).
  - `Chunk Hit@1` và `Precision@5` **không giảm** (nhờ Reranker lọc nhiễu).
  - Độ trễ trung bình mỗi query **nhỏ hơn hoặc tương đương M3** (nhờ chạy song song nhánh Graph).
- Ghi nhận kết quả vào [comparison_mini.md](./comparison_mini.md); nếu đạt tiêu chí thì chạy xác nhận lại trên full 100 câu ([golden_dataset.json](./golden_dataset.json)) và cập nhật [COMPARISON.md](./COMPARISON.md).
