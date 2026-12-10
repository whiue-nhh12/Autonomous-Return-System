# Kế hoạch cải thiện hệ thống RAG (Roadmap V5+)

Tài liệu tổng hợp lộ trình tối ưu dựa trên kết quả đo 100 câu hỏi trong [COMPARISON.md](./COMPARISON.md) (mốc tốt nhất hiện tại **V2**: `Chunk Hit@5 = 92.0%`, `Chunk Recall@5 = 71.4%`, `Chunk Hit@10 = 97.0%`, `Doc Hit@10 = 99.0%`).

---

## Tổng quan mục tiêu
- **Ngắn hạn (Retrieval):** Nâng `Chunk Recall@5` từ `71.4%` lên **`78% – 82%`** và kéo nhóm `Multi-Doc Comparison` (`MRR@5 = 0.500`), `Cross-Cutting Policy` (`Recall@5 = 65.3%`), `Versioned Policy Logic` (`Recall@5 = 50.0%`).
- **Trung hạn (End-to-End):** Đo chất lượng câu trả lời thực tế bằng Ragas (`faithfulness`, `answer_correctness`) và chốt `K` tối ưu (`5` vs `8`).
- **Production:** Đưa latency retrieval từ `~15s/câu` (CPU) xuống **`< 1–2s/câu`**.

---

## Giai đoạn 1 — Làm sạch dữ liệu & Ingestion *(0đ LLM khi query, hiệu quả ngay)*

1. **Dọn các phiên bản policy hết hiệu lực (`v1`) bị publish song song:**
   - **Vấn đề:** Trong [scripts/ingest_to_storage.py](../../scripts/ingest_to_storage.py), `stable_directory_doc_id` sinh `doc_id` theo tên file nên `27_shopviet_hang_hoa_v1.pdf` (*hết hiệu lực*) và `28_shopviet_hang_hoa_v2.pdf` (*đang áp dụng*) cùng bị publish song song với `01_thuong_mai_dien_tu_hang_hoa.pdf` — gây nhiễu chiếm chỗ Top-K ở `Q02`, `Q15`, `Q16`, `Q40`.
   - **Hành động:**
     - Nếu production không cần tìm bản cũ: retire/xóa `27_v1`, `29_v1` khỏi Qdrant + Elasticsearch.
     - Cập nhật `ingest_to_storage.py` để gán `doc_id` theo mã chính sách (`code` trong manifest) hoặc bỏ qua file có `status` hết hiệu lực khi chạy batch.

2. **Xử lý lỗi mất dấu tiếng Việt ở 2 hình của file `35` (`35#3`, `35#5`):**
   - **Phạm vi thực tế:** Chỉ **2 chunk ảnh** trong file `35_quy_dinh_chung_cu_va_luong_duyet_hoan_tra.pdf` bị lỗi dấu tiếng Việt (`30/31` file còn lại sạch 100%).
   - **Hành động:** Xem mục *"Cách xử lý lỗi OCR"* bên dưới; sau khi re-ingest file `35`, cập nhật lại nhãn `Q65` trong [golden_dataset.json](./golden_dataset.json) trỏ về `35#5`.

---

## Giai đoạn 2 — Tối ưu Retrieval cho câu Multi-Doc & Cross-Cutting

### Bước 2A: Thêm Diversity Cap theo `doc_id` *(0đ LLM, triển khai nhanh)*
- **Vấn đề:** Ở nhóm `Multi-Doc Comparison` và `Cross-Cutting Policy`, 1 tài liệu khớp mạnh thường chiếm 3–4 vị trí đầu trong Top-5, đẩy tài liệu thứ 2 và thứ 3 ra ngoài.
- **Hành động:** Sau bước rerank trong [rag/retrieval/pipeline.py](../../rag/retrieval/pipeline.py), thêm tham số tùy chọn `max_chunks_per_doc` (thử nghiệm `2` hoặc `3` chunk tối đa mỗi `doc_id` trong Top-K).
- **Kiểm chứng:** Chạy lại bộ 100 câu (mốc **V5**) và so sánh `Chunk Recall@5` + `MRR@5` với V2.

### Bước 2B: Conditional Query Decomposition *(tách câu hỏi con có điều kiện)*
- **Nguyên tắc:** Không chạy cho mọi câu (tránh chậm và loãng câu đơn). Chỉ kích hoạt cho ~15–20% câu so sánh / đa đối tượng (*"so sánh"*, *"khác nhau"*, *"giữa ... và ..."*, liệt kê nhiều ngành hàng).
- **Hành động:**
  1. Thêm nhãn routing `Decompose` vào [QueryClassifier](../../rag/retrieval/query_classifier.py).
  2. Tạo module riêng `rag/retrieval/query_decomposer.py` (không dùng chung `LLMQueryRewriter` vì rewriter hiện chặn việc tách/bỏ thực thể giữa các câu con).
  3. Tách thành tối đa `2–3` câu con, batch-encode cùng lúc với `bge-m3`, search/rerank riêng từng câu con rồi **trộn xen kẽ Round-Robin** (`#1` của từng câu con trước, rồi tới `#2`) để mọi ngành đều có slot trong Top-5/Top-8.
- **Kiểm chứng:** Chạy lại bộ 100 câu (mốc **V6**) và kiểm tra mức tăng ở `Multi-Doc Comparison` & `Cross-Cutting Policy`.

---

## Giai đoạn 3 — Đo GraphRAG & Chất lượng câu trả lời cuối (Ragas)

1. **Đo đóng góp thực tế của `graph_documents`:**
   - Mở rộng [evaluation/rag/metrics.py](./metrics.py) để tính thêm `Combined Recall@K` (gộp `rag_documents` + `source_chunks` từ `graph_documents` của Neo4j).
2. **Đánh giá End-to-End bằng Ragas (`faithfulness`, `answer_correctness`):**
   - Chạy trên ~30–50 câu đại diện (sử dụng sẵn `question` + `sample_answer` trong `golden_dataset.json`) để so sánh chất lượng **câu trả lời cuối** giữa **`K = 5`** và **`K = 8`**, từ đó chốt `K` chính thức cho production.

---

## Giai đoạn 4 — Tối ưu tốc độ cho Production

- **Có GPU:** Giữ `BAAI/bge-reranker-v2-m3` (từ ~`15s/câu` trên CPU xuống vài trăm ms).
- **Thuần CPU:** Benchmark phương án thay thế (`bge-reranker` nhỏ hơn / ONNX INT8 / API reranker với `candidate_count = 20`) trên bộ 100 câu để đảm bảo đạt SLA `< 1–2s` mà không tụt đáng kể `Chunk Hit@5`.

---

## Phụ lục: Cách xử lý lỗi OCR ở 2 hình (`35#3`, `35#5`) — Có cần đổi model không?

**Không nhất thiết phải tìm/cài một model OCR mới hoàn toàn.** Hệ thống của bạn đã có sẵn 2 lớp xử lý trong `IngestionPipeline`:
1. `DoclingParser` ([rag/ingestion/parser.py](../../rag/ingestion/parser.py)) đang bật `do_ocr = True` (mặc định dùng RapidOCR, vốn yếu dấu tiếng Việt nên sinh ra chữ mất dấu như `"Ti thiu 2 nh sn phm"`).
2. `VlmEnricher` ([rag/ingestion/vlm/vlm.py](../../rag/ingestion/vlm/vlm.py)) dùng Vision LLM (Gemini / OpenAI Vision) để đọc trực tiếp ảnh `BlockType.FIGURE`.

**Hai hướng giải quyết:**
- **Hướng 1 (Khuyên dùng, tận dụng VLM sẵn có):** Kiểm tra lại bước `VlmEnricher` xem vì sao text OCR lỗi từ Docling không được thay thế bằng output sạch của VLM (hoặc tắt `do_ocr` trên ảnh để `VlmEnricher` đọc trực tiếp ảnh bằng Gemini/OpenAI Vision — Vision LLM đọc bảng tiếng Việt có dấu chuẩn hơn RapidOCR rất nhiều).
- **Hướng 2 (Nếu muốn chạy OCR 100% local không gọi VLM API):** Đổi OCR backend trong `PdfPipelineOptions` của Docling sang engine có gói ngôn ngữ tiếng Việt (`vie`/`vi`) như **Tesseract (`vie`)** hoặc **PaddleOCR / EasyOCR** thay cho RapidOCR mặc định.
