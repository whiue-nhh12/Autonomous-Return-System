# Đánh giá & Phân tích Kết quả End-to-End Answer — Bộ Đầy đủ (100 câu hỏi)

Báo cáo đối chiếu hai phiên bản chạy End-to-End Answer trên toàn bộ [golden_dataset.json](./golden_dataset.json) (`100` câu hỏi, `merchant_id = shopviet_default`):
- **`G1` (Baseline 100 câu):** [report_answer_golden_set.json](./report_answer_golden_set.json)
- **`G2` (Sau nâng cấp Prompt + `routing_domains.json` + Judge 15k + sửa `Q38/Q87`):** [report_answer_golden_set_v2.json](./report_answer_golden_set_v2.json) & [report_answer_golden_set_v2.csv](./report_answer_golden_set_v2.csv)

---

## 1. Cấu hình hai phiên bản (`G1` vs `G2`)

| Thành phần | `G1` (Baseline 100 câu) | `G2` (Bản nâng cấp) |
| :--- | :--- | :--- |
| **Generator LLM** | `genai / gemini-3.5-flash-lite` | `genai / gemini-3.5-flash-lite` *(siết prompt tính toán, đọc bảng, đọc đủ `RAG-1..N`)* |
| **Judge LLM** | `groq / openai/gpt-oss-120b` (`[:8_000]` chars) | `Z.ai:GLM-5.3-Flash` (74 câu) + FPT `gpt-oss-120b` (26 câu), `[:15_000]` chars |
| **Query Classifier** | Lexical cũ + LLM | `routing_domains.json` (29 nhóm ngành/chéo) + LLM catalog (`GraphRag=100, MultiDoc=56`) |
| **Retrieval & Rerank** | `limit=10`, `max_chunks_per_doc=3`, `reranker=ON`, `with_graph=ON`, `cand=40` | Giống `G1` (`limit=10`, `max_chunks_per_doc=3`, `reranker=ON`, `with_graph=ON`) |

---

## 2. So sánh chỉ số tổng thể (`G1` vs `G2` — 100 câu)

| Chỉ số | Mini v1 (`30` câu) | Mini v2 (`30` câu) | `G1` (`100` câu) | **`G2` (`100` câu)** | Delta (`G2` vs `G1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Verdicts (`PASS / PARTIAL / FAIL`)** | `20 / 8 / 2` (`66.7%`) | `24 / 5 / 1` (`80.0%`) | `78 / 14 / 8` (`78.0%`) | **`85 / 11 / 4`** (**`85.0%`**) | **`+7 PASS`, `-4 FAIL`** |
| **Quality Score** | `0.8817` | `0.9280` | `0.8942` | **`0.9335`** | **`+0.0393`** |
| **Faithfulness** | `0.9817` | `0.9667` | `0.9481` | **`0.9744`** | **`+0.0263`** |
| **Answer Correctness** | `0.8100` | `0.9033` | `0.8605` | **`0.9163`** | **`+0.0558`** |
| **Answer Relevancy** | `0.8867` | `0.9617` | `0.9167` | **`0.9592`** | **`+0.0425`** |
| **Context Sufficiency** | `0.9317` | `0.9933` | `0.9560` | **`0.9910`** | **`+0.0350`** |
| **Semantic Similarity (`bge-m3`)** | `0.8107` | `0.8412` | `0.8151` | **`0.8207`** | `+0.0056` |
| **Number Recall** | `71.5%` | `86.5%` | `66.7%` | **`73.5%`** | **`+6.8%`** |
| **Citation Present / Valid** | `100% / 100%` | `100% / 100%` | `98.0% / 100.0%` | **`100.0% / 100.0%`** | **`+2.0% / 0%`** |
| **Non-Empty Rate** | `100.0%` | `100.0%` | `98.0%` | **`100.0%`** | **`+2.0%`** |
| **Total Latency avg** | `12,232 ms` | — | `3,906 ms` | `8,481 ms` *(retrieval `5,787` + gen `2,096`)* | — |

*(Lưu ý: bảng `retrieval` trong cả `G1` và `G2` ghi `0.0%` do bước chấm Judge cuối chạy ở chế độ `--from-predictions` offline nên không truyền `doc_source_names`.)*

---

## 3. Biến động câu hỏi từ `G1` → `G2`

- **13 câu cải thiện lên `PASS`:** `Q03`, `Q27`, `Q28`, `Q30`, `Q31`, `Q41`, `Q47`, `Q63`, `Q73`, `Q79`, `Q87`, `Q96`, `Q100`.
  - Nhóm `MultiDoc` mới (`routing_domains.json`): **`Q28`, `Q30`, `Q96`, `Q100` đều PASS cả 4**.
  - Nhóm bị cắt context Judge `8k` trước đây: **`Q31`, `Q41` đều PASS**.
  - Nhóm lỗi tính toán / so sánh bảng của Generator: **`Q03`, `Q27`, `Q47`, `Q63`, `Q73`, `Q79` đều PASS**.
  - Sửa ground-truth `CS-14`: **`Q87` PASS** (`Q38` lên `PARTIAL 0.50`, `faith=1.0`).
- **6 câu lùi từ `PASS` → `PARTIAL`/`FAIL`:** `Q12`, `Q14`, `Q34`, `Q37`, `Q95` (`PARTIAL`, `faith >= 0.75–1.0`) và `Q56` (`FAIL`, thiếu chunk mục 5 `CS-28` do biến thể rewrite).

---

## 4. Phân tích `15` câu chưa `PASS` trong `G2` (`4 FAIL` + `11 PARTIAL`)

### A. 4 câu `FAIL`

| Câu | `Faith` / `Corr` | Nguyên nhân gốc |
| :--- | :---: | :--- |
| **`Q05`** | `0.40` / `0.30` | `CS-03` có mặt nhưng thiếu chunk quy định phí gửi trả `30.000 VND` khi đổi size (`CS-28` chiếm 5 slots), khiến model đoán sai mức phí và người chịu phí. |
| **`Q56`** | `0.20` / `0.20` | `CS-28 v1/v2` có `#4, #5, #7, #8` trong top-10 nhưng thiếu đoạn điều kiện nhận hỗ trợ phí (được chấp nhận hoàn tiền, mã vận đơn giao thành công, không do người bán tự vận chuyển) → model báo không có thông tin. |
| **`Q75`** | `0.90` / `0.20` | Xung đột `v1` vs `v2`: câu hỏi `1.800.000 VND` có `REF` viết theo `v1` (`> 2 triệu` không cần video), trong khi model trả lời theo `CS-27 v2` (`> 1 triệu` bắt buộc video). |
| **`Q76`** | `0.65` / `0.40` | Đã kéo được `CS-08` (Khóa học video) nhờ `MultiDoc`, nhưng `CS-27 v1/v2` vẫn chiếm `5/10` slots nên thiếu `CS-03` (Thời trang); đồng thời model suy diễn thiếu chính xác mốc khởi điểm của `CS-08`. |

### B. 11 câu `PARTIAL`

| Nhóm nguyên nhân | Số câu | Chi tiết |
| :--- | :---: | :--- |
| **Generator bỏ sót 1 ý phụ** *(đều `faith = 0.93–1.0`)* | **7** | `Q12` (thiếu `60 phút`), `Q34` (thiếu ảnh nhãn & số lô), `Q35` (thiếu ảnh/bao bì/số lô/tem), `Q37` (thiếu `15 ngày` sách thiếu trang), `Q46` (thiếu quyền hủy khi giao trễ `> 7 ngày`), `Q72` (thiếu `15.000 VND` từ `GRAPH-7` & kiểm tra ngoại quan), `Q95` (thiếu hậu quả vi phạm/chế tài tài khoản). |
| **Thiếu 1 chunk cụ thể ở Retrieval** | **2** | `Q38` (`faith=1.0`, thiếu chunk chứa `ISBN` của `CS-14`), `Q61` (`faith=1.0`, thiếu `CS-33#6` về `Ví PayViet` & xác minh danh tính). |
| **Xung đột `v1`/`v2`** | **1** | `Q02` (`faith=1.0, corr=0.70` — đúng `CS-01`, thêm `CS-27 v2` gây lệch `REF`). |
| **Lỗi ghép nhánh bảng** | **1** | `Q14` (`faith=0.75, corr=0.90` — nêu đúng duyệt thủ công 5 ngày nhưng vẫn dính `"100%"` sang nhánh `> 20 triệu`). |

---

## 5. Đánh giá chung & Bước tinh chỉnh tiếp theo (nếu muốn đẩy lên `~90% PASS`)

Với **`85% PASS` (`Quality = 0.9335`, `Correctness = 91.6%`, `Context Sufficiency = 99.1%`)** trên toàn bộ 100 câu đa ngành, hệ thống RAG + Answer đã đạt độ tin cậy cao. Nếu muốn tối ưu thêm 1 vòng nhỏ:
1. **Giảm `max_chunks_per_doc` từ `3` xuống `2` (hoặc chặn theo `policy_code`)** khi `MultiDoc` bật để `Q76` không bị `CS-27 v1+v2` lấy `5/10` slots và `Q05` nhường chỗ cho chunk `30.000 VND` của `CS-03`.
2. **Thử A/B bỏ `graph_doc` JSON khỏi prompt LLM** (giữ GraphRAG ở Fusion + Rerank) và **tắt `QueryRewrite`/`HyDE`** để tránh dao động retrieval như `Q56`, đồng thời tăng tốc độ và giảm token.
