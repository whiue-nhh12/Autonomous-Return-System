# So sánh các phiên bản cấu hình RAG Retrieval — Bộ Mini (30 câu hỏi)

Báo cáo theo dõi các lần chạy trên bộ [golden_dataset_mini.json](./golden_dataset_mini.json) (`30` câu hỏi, phủ `18` nhóm loại câu hỏi, `merchant_id = shopviet_default`, `embedding = BAAI/bge-m3`, `K = 1, 3, 5, 10`).

---

## 1. Tổng quan các phiên bản đã thử nghiệm

| Phiên bản | File báo cáo | Cấu hình thực tế | Reranker fallback | Routing (`status_worthy`) | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **M1 — Rerank + HyDE + Rewrite (`cap=3`, no Graph)** | *(đã bị M2 ghi đè)* | `classify=ON` (`groq`), `rewrite=ON` (`genai`), `hyde=ON` (`genai`), `reranker=ON`, `max_per_doc=3`, `graph_rag=OFF` | `0 / 30` | `GraphRag=27`, `MultiDoc=7` | Chạy sau khi sửa `Q16`, `Q30`; `Doc Hit@10 = 100%` |
| **M2 — Lượt thử 2 (cùng cấu hình M1)** | [report_mini.json](./report_mini.json) | Giống hệt M1 (`classify=ON`, `rewrite=ON`, `hyde=ON`, `reranker=ON`, `max_per_doc=3`, `graph_rag=OFF`) | `0 / 30` | `GraphRag=27`, `MultiDoc=7` | **`Q95` thoát trượt lên `rank=4`**; `Chunk Hit@10 = 93.3%` |
| **M3 — Full Pipeline (`+ GraphRAG`)** | [report_mini_with-graph.json](./report_mini_with-graph.json) | Giống M2 + bật **`graph_rag=ON`** (`--with-graph`) | `0 / 30` | `GraphRag=27`, `MultiDoc=7` | **Chỉ số bằng hệt M2** (chỉ 3/30 câu đổi nhẹ vị trí không phải đáp án) |

---

## 2. So sánh chỉ số tổng thể (M1 → M3)

### A. Cấp độ Chunk (Chunk-Level Metrics)

| Cutoff `K` | Chỉ số | M1 | M2 (`graph=OFF`) | M3 (`graph=ON`) | Delta (M3 vs M2) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`@1`** | `Hit@1` | 46.7% | 46.7% | 46.7% | `0.0%` |
| | `Recall@1` | 21.4% | 21.4% | 21.4% | `0.0%` |
| | `MRR@1` | 0.4667 | 0.4667 | 0.4667 | `0.0000` |
| **`@3`** | `Hit@3` | **73.3%** | 70.0% | 70.0% | `0.0%` |
| | `Recall@3` | **45.4%** | 44.3% | 44.3% | `0.0%` |
| | `Precision@3` | **35.6%** | 34.4% | 34.4% | `0.0%` |
| | `MRR@3` | **0.5722** | 0.5611 | 0.5611 | `0.0000` |
| | `NDCG@3` | **0.4595** | 0.4517 | 0.4517 | `0.0000` |
| **`@5`** | `Hit@5` | 83.3% | **86.7%** | **86.7%** | `0.0%` |
| | `Recall@5` | 56.5% | **57.6%** | **57.6%** | `0.0%` |
| | `Precision@5` | 25.3% | **26.0%** | **26.0%** | `0.0%` |
| | `MRR@5` | 0.5956 | **0.6011** | **0.6011** | `0.0000` |
| | `NDCG@5` | 0.5056 | **0.5112** | **0.5112** | `0.0000` |
| **`@10`** | `Hit@10` | 90.0% | **93.3%** | **93.3%** | `0.0%` |
| | `Recall@10` | 66.4% | **68.7%** | **68.7%** | `0.0%` |
| | `Precision@10` | 15.7% | **16.3%** | **16.3%** | `0.0%` |
| | `MRR@10` | 0.6051 | **0.6100** | **0.6100** | `0.0000` |
| | `NDCG@10` | 0.5522 | **0.5618** | **0.5618** | `0.0000` |

### B. Cấp độ Tài liệu (Document-Level Metrics)

| Cutoff `K` | Chỉ số | M1 | M2 (`graph=OFF`) | M3 (`graph=ON`) | Delta (M3 vs M2) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`@1`** | `Doc Hit@1` | 76.7% | 76.7% | 76.7% | `0.0%` |
| | `Doc Recall@1` | 63.3% | 63.3% | 63.3% | `0.0%` |
| **`@3`** | `Doc Hit@3` | 90.0% | 90.0% | 90.0% | `0.0%` |
| | `Doc Recall@3` | 77.2% | 77.2% | 77.2% | `0.0%` |
| **`@5`** | `Doc Hit@5` | 96.7% | 96.7% | 96.7% | `0.0%` |
| | `Doc Recall@5` | 82.8% | 82.8% | 82.8% | `0.0%` |
| **`@10`** | `Doc Hit@10` | **100.0%** | **100.0%** | **100.0%** | `0.0%` |
| | `Doc Recall@10` | 93.3% | 93.3% | 93.3% | `0.0%` |
| | `Doc MRR@10` | **0.8420** | 0.8414 | 0.8414 | `0.0000` |
| | `Doc NDCG@10` | **0.8302** | 0.8296 | 0.8296 | `0.0000` |

---

## 3. Nhận xét giữa M1, M2 và M3

- **M3 (`graph_rag=ON`) vs M2 (`graph_rag=OFF`):** Toàn bộ chỉ số Chunk & Document ở `@1/@3/@5/@10` **trùng khớp 100%** (chỉ có `Q77`, `Q95`, `Q100` xê dịch nhẹ vị trí các chunk nhiễu do `Rewrite`/`HyDE`). Nguyên nhân là vì `--with-graph` truy vấn Neo4j để trả về `graph_documents` (`PolicyRule` + `evidence`) **song song cho bước sinh câu trả lời**, không thay đổi danh sách/thứ hạng `rag_documents` dùng để chấm điểm retrieval.
- **M2/M3 vs M1:** `Q95` thoát trượt `@10`, lên `rank = 4`, giúp `Chunk Hit@5` đạt `86.7%`, `Chunk Hit@10` đạt `93.3%`, giữ vững `Doc Hit@10 = 100.0%`, `Q16` (`rank=1`), `Q30` (`rank=3`).

---

## 4. Thống kê theo nhóm câu hỏi ở `@5` (M1 → M2)

| Nhóm câu hỏi | Số câu | M1 `Hit@5` / `Rec@5` | M2 `Hit@5` / `Rec@5` | M2 `Chunk MRR@5` | M2 `Doc Hit@5` / `Rec@5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Evidence & Approval Workflow` | 3 | 33.3% / 33.3% | **66.7% / 44.4%** | **0.417** | 100.0% / 88.9% |
| `Cross-Cutting Policy` | 3 | 66.7% / 27.8% | 66.7% / 27.8% | 0.444 | 100.0% / 72.2% |
| `Versioned Policy Logic` | 2 | 50.0% / 25.0% | 50.0% / 25.0% | 0.500 | 100.0% / 50.0% |
| `Condition & Threshold Logic` | 4 | 75.0% / 45.8% | 75.0% / 45.8% | 0.625 | 75.0% / 75.0% |
| `Edge Case & Exception` | 2 | 100.0% / 41.7% | 100.0% / 41.7% | 0.625 | 100.0% / 100.0% |
| `Multi-Doc Comparison` | 2 | 100.0% / 50.0% | 100.0% / 50.0% | 0.600 | 100.0% / 50.0% |
| `Numerical Calculation` | 3 | 100.0% / 61.1% | 100.0% / 61.1% | 0.833 | 100.0% / 100.0% |
| `Single-Doc Retrieval` | 1 | 100.0% / 100.0% | 100.0% / 100.0% | 0.250 | 100.0% / 100.0% |
| `Cross-category Exclusions` | 1 | 100.0% / 25.0% | 100.0% / 25.0% | 0.333 | 100.0% / 33.3% |
| `Edge Case & Automated Approval` (`Q30`) | 1 | 100.0% / 20.0% | 100.0% / 20.0% | 0.333 | 100.0% / 66.7% |
| `Multi-Chunk Synthesis` (`Q83`) | 1 | 100.0% / 66.7% | 100.0% / 66.7% | 1.000 | 100.0% / 100.0% |
| 7 nhóm đơn còn lại (`Q06, Q07, Q08, Q10, Q14, Q16, Q20`) | 7 | **100.0% / 100.0%** | **100.0% / 100.0%** | 0.25–1.00 | **100.0% / 100.0%** |

---

## 5. Các câu hỏi trượt `Chunk@10` (M1: 3 câu → M2: 2 câu)

| Câu hỏi | Phiên bản bị trượt | Trạng thái Doc@10 | Chunk bị thiếu | Ghi chú nguyên nhân |
| :--- | :---: | :---: | :--- | :--- |
| **`Q95`** | M1 *(M2 đã pass ở `rank = 4`)* | `doc HIT` (`0.67`) | `40#2` | M2 đã kéo được `34#3` và `35#6` lên Top-4/5 (`Chunk Rec@10 = 66.7%`). |
| **`Q52`** | M1, M2 | `doc HIT` (`0.50`) | `27_v1#4/#5`, `28_v2#4/#5` | Chỉ lấy được 1 trong 2 bản `v1/v2` và các chunk ví dụ cuối file chiếm chỗ trước. |
| **`Q65`** | M1, M2 | `doc HIT` (`1.00`) | `35_...#2`, `35_...#3` *(thực tế là `#5`)* | Lỗi OCR bảng ảnh `35#5` + nhãn đang trỏ `#2/#3`. |
