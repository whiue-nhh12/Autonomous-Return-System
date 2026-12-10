# Đánh giá & Phân tích Kết quả End-to-End Answer — Bộ Mini (30 câu hỏi)

Báo cáo phân tích kết quả chạy live End-to-End Answer trên [golden_dataset_mini.json](./golden_dataset_mini.json) (`30` câu hỏi, `18` nhóm loại câu hỏi, `merchant_id = shopviet_default`), lưu từ [report_answer_mini_graph.json](./report_answer_mini_graph.json) và [report_answer_mini_graph.csv](./report_answer_mini_graph.csv).

---

## 1. Cấu hình phiên bản đã chạy (`A1 — Live Full Pipeline + GraphRAG`)

| Thành phần | Giá trị thực tế |
| :--- | :--- |
| **Mode / Dataset** | `live` · [golden_dataset_mini.json](./golden_dataset_mini.json) (`30` câu hỏi) |
| **Generator LLM** | `genai / gemini-3.5-flash-lite` |
| **Judge LLM** | `groq / openai/gpt-oss-120b` |
| **Embedding Model** | `BAAI/bge-m3` |
| **Retrieval Augmentation** | `classify=ON`, `rewrite=ON`, `hyde=ON` |
| **Reranker & Diversity Cap** | `reranker=ON` (`cand=40`, fallback `0 / 30`), `max_chunks_per_doc=3`, `limit=5` |
| **GraphRAG** | `graph_rag=ON`, `graph_chunk_fusion=ON` (`graph_rrf_weight=0.75`) |
| **Routing (`status_worthy`)** | `GraphRag=27`, `MultiDoc=13` |

---

## 2. Chỉ số tổng thể (30 câu hỏi)

### A. Chỉ số chất lượng câu trả lời (End-to-End Answer Metrics)

| Chỉ số | Giá trị | Nhận xét |
| :--- | :---: | :--- |
| **Quality Score** | **0.8817** | Trung bình có trọng số (`faith=0.35`, `corr=0.40`, `rel=0.15`, `sim=0.10`) |
| **Verdicts (`PASS / PARTIAL / FAIL`)** | **20 / 8 / 2** | Tỷ lệ `PASS` đạt **66.7%** (`20/30`), `PARTIAL` **26.7%**, `FAIL` **6.7%** |
| **Faithfulness** | **0.9817** | Rất cao (~98.2%), model bám sát ngữ cảnh, gần như không bịa thông tin |
| **Answer Correctness** | **0.8100** | Điểm nghẽn chính: bị kéo xuống bởi thiếu ý/thiếu doc chéo ở `10` câu |
| **Answer Relevancy** | **0.8867** | Phần lớn trả lời đúng trọng tâm câu hỏi |
| **Context Sufficiency** | **0.9317** | Ngữ cảnh đủ ý cho đa số câu hỏi, trừ các câu đa tài liệu (`Q15`, `Q28`, `Q100`) |
| **Semantic Similarity (`bge-m3`)** | **0.8107** | Độ tương đồng ngữ nghĩa với đáp án tham chiếu đạt mức tốt |
| **Number Recall** | **0.7148** (`71.5%`) | Chưa cao do một số câu bỏ sót mốc ngày/mức % hoặc thiếu doc ngành hàng khác |
| **Citation Present / Valid** | **100.0% / 100.0%** | Mọi câu trả lời đều có `[RAG-n]` / `[GRAPH-n]` và trích dẫn hợp lệ 100% |
| **Non-Empty Rate** | **100.0%** | Không có câu trả lời rỗng |

### B. Chỉ số Retrieval đi kèm (`K = 1, 3, 5`) & Độ trễ

| Cutoff `K` | Chunk `Hit` | Chunk `Recall` | Chunk `Precision` | Chunk `MRR` | Chunk `NDCG` | Doc `Hit` | Doc `Recall` | Doc `Precision` | Doc `MRR` | Doc `NDCG` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`@1`** | 53.3% | 24.0% | 53.3% | 0.5333 | 0.5333 | 80.0% | 66.1% | 80.0% | 0.8000 | 0.8000 |
| **`@3`** | 90.0% | 59.5% | 45.6% | 0.7056 | 0.5809 | 93.3% | 81.7% | 36.7% | 0.8611 | 0.7993 |
| **`@5`** | **96.7%** | **70.2%** | 33.3% | 0.7206 | 0.6222 | **100.0%** | **90.6%** | 25.3% | 0.8761 | 0.8431 |

| Thành phần độ trễ (`latency_ms`) | Trung bình (ms) | Tỷ trọng |
| :--- | :---: | :---: |
| **Retrieval** | `7,276.90` (~7.28s) | ~59.5% |
| **Answer Generation** | `4,502.29` (~4.50s) | ~36.8% |
| **Total** | **`12,232.36`** (~12.23s) | 100% |

---

## 3. Thống kê theo nhóm câu hỏi (`by_category`)

Sắp xếp theo `answer_quality_score` từ thấp đến cao để thấy rõ nhóm nào đang kéo điểm xuống:

| Nhóm câu hỏi | Số câu | `PASS / PARTIAL / FAIL` | `Quality` | `Faith` | `Corr` | `Rel` | `Ctx Suf` | `Num Rec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Cross-category Exclusions`** | 1 | `0 / 0 / 1` | **0.5510** | 0.9000 | **0.3000** | 0.3000 | 0.5000 | — |
| **`Cross-Cutting Policy`** | 3 | `0 / 3 / 0` | **0.6560** | 0.9667 | **0.3833** | 0.5833 | 0.7167 | 0.6111 |
| **`High Value Escalation Logic`** | 1 | `0 / 1 / 0` | **0.7026** | **0.7000** | 0.6000 | 0.9000 | 0.9000 | 0.6667 |
| **`Multi-Doc Comparison`** | 2 | `1 / 0 / 1` | **0.7460** | 1.0000 | **0.5500** | 0.6500 | 0.7000 | 0.6666 |
| **`Multi-Doc Policy Logic`** | 1 | `0 / 1 / 0` | **0.8700** | 1.0000 | 0.7500 | 0.9000 | 1.0000 | 0.6667 |
| **`Condition & Threshold Logic`** | 4 | `2 / 2 / 0` | **0.8744** | 0.9875 | 0.7750 | 0.9125 | 1.0000 | 0.6667 |
| **`Edge Case & Exception`** | 2 | `1 / 1 / 0` | **0.8814** | 1.0000 | 0.8000 | 0.9000 | 1.0000 | 0.6666 |
| **`Evidence & Approval Workflow`** | 3 | `3 / 0 / 0` | **0.9434** | 1.0000 | 0.9000 | 1.0000 | 1.0000 | 1.0000 |
| **10 nhóm `PASS` 100% còn lại** | 13 | `13 / 0 / 0` | **0.9733–0.9933** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0.00–1.00 |

*(10 nhóm đạt `PASS` tuyệt đối gồm: `Conditional Matrix Logic`, `Time Boundary & Exclusions`, `Single-Doc Retrieval`, `Edge Case & Automated Approval`, `Fee Structure Logic`, `Numerical Calculation`, `Abuse Prevention Rules`, `Versioned Policy Logic`, `Matrix Table Lookup`, `Multi-Chunk Synthesis`.)*

---

## 4. Phân tích nguyên nhân chi tiết 10 câu `FAIL` / `PARTIAL`

Đối chiếu trực tiếp nội dung `rag_documents` và `graph_documents` trong [report_answer_mini_graph.json](./report_answer_mini_graph.json), 10 câu cần xem lại thuộc **3 nhóm nguyên nhân**:

### Nhóm A — Thiếu chunk / thiếu tài liệu chéo ở `limit=5` (`5/10` câu)

Dù `Doc Hit @5 = 100%`, với `limit=5` và `max_chunks_per_doc=3`, một tài liệu (hoặc cặp `v1` + `v2`) dễ chiếm hết 3–5 vị trí đầu, đẩy tài liệu ngành hàng/chính sách chéo liên quan ra ngoài:

| Câu hỏi | Verdict | `Faith` / `Corr` | Nguồn thực tế trong Top-5 | Nguyên nhân cụ thể |
| :--- | :---: | :---: | :--- | :--- |
| **`Q15`** | `FAIL` | `1.00` / `0.20` | `CS-01` (2), `CS-27 v1/v2` (3) | Hỏi 3 ngành (TMĐT, Thời trang, Khóa học video), nhưng `CS-01` + `CS-27` chiếm kín `5/5` slots, thiếu hoàn toàn `CS-03` (`14 ngày`) và `CS-08` (`7 ngày`, `< 20%`). |
| **`Q28`** | `FAIL` | `0.90` / `0.30` | `CS-19` (3), `CS-01` (1), `CS-02` (1) | Cần `CS-05` (**Vé máy bay**: `no-show`, `Saver`), nhưng `CS-19` (**Vé sự kiện**) chiếm `3/5` slots nên câu trả lời bị lệch sang vé sự kiện. |
| **`Q61`** | `PARTIAL` | `1.00` / `0.35` | `CS-33` (3), `CS-28 v2` (1), `CS-19` (1) | Lấy được đoạn hoàn voucher (`30 ngày`) nhưng thiếu đoạn quy định hoàn tiền về `Ví PayViet` và `xác minh danh tính`. |
| **`Q75`** | `PARTIAL` | `0.90` / `0.30` | `CS-27 v2` (3), `CS-11` (1), `CS-35` (1) | Thiếu chi tiết nơi gửi chứng cứ qua `ứng dụng ShopViet`; đồng thời `CS-27 v2` (video > 1 triệu) xung đột với đáp án tham chiếu viết theo `v1` (> 2 triệu). |
| **`Q100`** | `PARTIAL` | `1.00` / `0.50` | `CS-28 v1` (3), `CS-28 v2` (2) | Cả `5/5` slots bị `CS-28 v1` (hết hiệu lực) và `CS-28 v2` chiếm kín, không kéo được `CS-38` (`1 Xu = 1 VND`, tối đa `50%`). |

### Nhóm B — Context đã có đủ nhưng Generator bỏ sót hoặc tổng hợp nhầm (`4/10` câu)

Kiểm tra text trong `rag_documents` xác nhận các mốc số liệu/điều kiện **đều đã xuất hiện trong Top-5**, nhưng `gemini-3.5-flash-lite` tóm tắt thiếu hoặc suy diễn nhầm dòng bảng:

| Câu hỏi | Verdict | `Faith` / `Corr` | Dữ kiện đã có trong Context | Lỗi của Generator |
| :--- | :---: | :---: | :--- | :--- |
| **`Q10`** | `PARTIAL` | `1.00` / `0.75` | `CS-07` có đủ `"5 ngày"` và `"thủ công"` | Chỉ trả lời tỷ lệ hoàn & phí `5%`, bỏ sót thời gian xử lý `5 ngày làm việc` và bước `duyệt thủ công`. |
| **`Q14`** | `PARTIAL` | `0.70` / `0.60` | `CS-10` có cả `"100%"` (nhánh nhỏ hơn) và `"Theo kết quả"` (> 20 triệu) | Gộp nhầm `"Mức hoàn 100%"` sang giao dịch `25.000.000 VND`, trái quy định `"Theo kết quả"`. |
| **`Q64`** | `PARTIAL` | `1.00` / `0.60` | `CS-34`, `CS-40` có đủ `"từ chối"`, `"ghi nhận"`, `"vĩnh viễn"` | Tóm tắt quá ngắn (chỉ nêu khóa 90 ngày), bỏ sót từ chối yêu cầu, ghi nhận vi phạm và khả năng khóa vĩnh viễn. |
| **`Q77`** | `PARTIAL` | `0.95` / `0.80` | `CS-02` có `"2 ngày làm việc"` | Trả lời đúng từ chối, trả máy, hoàn `0%`, nhưng bỏ sót thời gian kiểm định `2 ngày làm việc`. |

### Nhóm C — Xung đột `v1` (hết hiệu lực) vs `v2` (đang áp dụng) trong môi trường benchmark (`Q02`, `Q75`, `Q100`)

| Câu hỏi | Verdict | `Faith` / `Corr` | Bản chất vấn đề |
| :--- | :---: | :---: | :--- |
| **`Q02`** | `PARTIAL` | `1.00` / `0.40` | `RAG-1` là `CS-27 v2` (đang áp dụng: đơn 2.5M ≤ 3M **duyệt tự động**, video > 1M), `RAG-2` là `CS-27 v1` (hết hiệu lực: > 2M **duyệt thủ công**). Generator nêu trung thực cả hai bản, nhưng `REF` chỉ viết theo `v1` nên Judge trừ `corr=0.40`. |

---

## 5. Đề xuất hành động tiếp theo

1. **Tăng `--limit 8` và giảm `--max-chunks-per-doc 2`** (như cấu hình 2B trong [COMMANDS.md](./../../scripts/COMMANDS.md#L90-L102)):
   - Giảm trần mỗi doc từ `3` xuống `2` giúp tránh một doc (`CS-19`, `CS-27`, `CS-28`, `CS-33`) chiếm kín slots, đồng thời `limit=8` mở chỗ cho tài liệu chéo (`CS-03`, `CS-05`, `CS-08`, `CS-38`).
2. **Tách rõ môi trường vận hành vs benchmark phiên bản:**
   - Khi chạy production, nạp với `--group-by-code --skip-expired --retire-expired` để loại bỏ hoàn toàn các bản `v1` hết hiệu lực khỏi index (giải quyết nhiễu cho `Q02`, `Q75`, `Q100`).
3. **Siết prompt Generator (hoặc nâng cấp model Generator):**
   - Yêu cầu liệt kê đủ các trường bắt buộc trong câu trả lời (*thời hạn/thời gian xử lý, kênh thực hiện, điều kiện/ngoại lệ*) và tuyệt đối không ghép mức hoàn của dòng bảng này sang ngưỡng tiền khác (`Q14`).
4. **Phân tách sub-query theo ngành hàng cho `MultiDoc` (`Q15`, `Q28`):**
   - Khi câu hỏi nhắc nhiều ngành hàng cụ thể, truy vấn tách riêng theo từng đối tượng trước khi hợp nhất sẽ tránh bị ngành có tên gần giống (`Vé sự kiện` thay vì `Vé máy bay`) lấn át Top-K.
