# So sánh các phiên bản cấu hình RAG Retrieval (100 câu hỏi)

Báo cáo tổng hợp và đối chiếu 5 cấu hình đã chạy trên bộ [golden_dataset.json](./golden_dataset.json) (`100` câu hỏi, `merchant_id = shopviet_default`, `embedding = BAAI/bge-m3`, `K = 1, 3, 5, 10`).

---

## 1. Tổng quan các phiên bản đã thử nghiệm

| Phiên bản | File báo cáo | Cấu hình thực tế | Reranker fallback | Routing (`status_worthy`) | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **V1 — Hybrid RRF (Baseline)** | [last_report.json](./last_report.json) | Elasticsearch (PyVi BM25) + Qdrant (`bge-m3`) + RRF *(reranker timeout 2s nên fallback 100%)* | `100 / 100` | Lexical | Baseline thuần Hybrid RRF |
| **V2 — Hybrid + Reranker** | [report_rerank.json](./report_rerank.json) | Hybrid RRF + `BAAI/bge-reranker-v2-m3`, `classify=OFF`, `hyde=OFF`, `rewrite=OFF`, `graph_rag=OFF`, `cand=20` | `0 / 100` | Lexical | **Đạt điểm cao nhất hiện tại** |
| **V3 — + Graph + LLM Classify** | [report_rerank_graph_classify.json](./report_rerank_graph_classify.json) | Giống V2, bật `--with-graph` & `classify=ON` (`gemini-3.5-flash-lite`), `hyde=OFF`, `rewrite=OFF`, `cand=40` | `0 / 100` | LLM + Lexical | Mở phễu 40 gặp nhiễu `v1/v2` ở `Q02`, `Q15` |
| **V4 — Full Pipeline** | [report_full_pipeline.json](./report_full_pipeline.json) | Bật đủ: `classify=ON`, `rewrite=ON`, `hyde=ON`, `reranker=ON`, `graph_rag=ON`, `cand=40` | `0 / 100` | `GraphRag=90`, `Normal=10` | Gần như trùng V3, tốn thêm LLM/embed |
| **V5 — Full + MultiDoc Cap (`3`)** | [report_full_pipeline.json](./report_full_pipeline.json) | Bật đủ (`classify` Groq + `graph` Groq + `rewrite/hyde` Gemini riêng) + `max_chunks_per_doc=3` (chỉ áp khi `MultiDoc`) | `0 / 100` | `GraphRag=80`, `MultiDoc=18`, `Normal=9` | **`Chunk Hit@5` (`94%`), `Doc Hit@5` (`97%`) & `Doc MRR@10` (`0.9209`) cao nhất** |

---

## 2. So sánh chỉ số tổng thể (V1 → V5)

### A. Cấp độ Chunk (Chunk-Level Metrics)

| Cutoff `K` | Chỉ số | V1 (RRF Baseline) | V2 (+ Reranker) | V3 (+ Graph + Classify) | V4 (Full Pipeline) | V5 (Full + MultiDoc Cap=3) | Delta (V5 vs V4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`@1`** | `Hit@1` | 67.0% | **71.0%** | 70.0% | 70.0% | 67.0% | -3.0% |
| | `Recall@1` | 29.3% | **32.8%** | 32.4% | 32.4% | 31.3% | -1.1% |
| | `MRR@1` | 0.6700 | **0.7100** | 0.7000 | 0.7000 | 0.6700 | -0.0300 |
| **`@3`** | `Hit@3` | 86.0% | **87.0%** | 86.0% | 86.0% | **87.0%** | **+1.0%** |
| | `Recall@3` | 56.2% | **62.6%** | 61.5% | 61.5% | 61.3% | -0.2% |
| | `Precision@3` | 45.0% | **49.3%** | 48.3% | 48.3% | 48.0% | -0.3% |
| | `MRR@3` | 0.7533 | **0.7800** | 0.7683 | 0.7683 | 0.7550 | -0.0133 |
| | `NDCG@3` | 0.5830 | **0.6433** | 0.6333 | 0.6333 | 0.6246 | -0.0087 |
| **`@5`** | `Hit@5` | 91.0% | 92.0% | 92.0% | 92.0% | **94.0%** | **+2.0%** |
| | `Recall@5` | 68.2% | **71.4%** | 71.2% | 71.2% | 71.3% | **+0.1%** |
| | `Precision@5` | 33.0% | **34.6%** | 34.4% | 34.4% | 33.8% | -0.6% |
| | `MRR@5` | 0.7653 | **0.7915** | 0.7823 | 0.7823 | 0.7720 | -0.0103 |
| | `NDCG@5` | 0.6419 | **0.6867** | 0.6808 | 0.6808 | 0.6728 | -0.0080 |
| **`@10`** | `Hit@10` | 95.0% | **97.0%** | 95.0% | 95.0% | 96.0% | **+1.0%** |
| | `Recall@10` | 78.5% | **80.5%** | 80.1% | 80.1% | 78.6% | -1.5% |
| | `Precision@10` | 19.2% | **19.7%** | 19.6% | 19.6% | 18.9% | -0.7% |
| | `MRR@10` | 0.7701 | **0.7984** | 0.7865 | 0.7865 | 0.7747 | -0.0118 |
| | `NDCG@10` | 0.6860 | **0.7263** | 0.7202 | 0.7201 | 0.7046 | -0.0155 |

### B. Cấp độ Tài liệu (Document-Level Metrics)

| Cutoff `K` | Chỉ số | V1 (RRF Baseline) | V2 (+ Reranker) | V3 (+ Graph + Classify) | V4 (Full Pipeline) | V5 (Full + MultiDoc Cap=3) | Delta (V5 vs V4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`@1`** | `Doc Hit@1` | 82.0% | **89.0%** | 88.0% | 88.0% | **89.0%** | **+1.0%** |
| | `Doc Recall@1` | 71.6% | **76.8%** | 76.2% | 76.2% | **76.8%** | **+0.6%** |
| **`@3`** | `Doc Hit@3` | 91.0% | 92.0% | 92.0% | 92.0% | **94.0%** | **+2.0%** |
| | `Doc Recall@3` | 84.1% | **87.0%** | 85.8% | 85.8% | 84.7% | -1.1% |
| **`@5`** | `Doc Hit@5` | 95.0% | 93.0% | 93.0% | 93.0% | **97.0%** | **+4.0%** |
| | `Doc Recall@5` | **90.2%** | 89.5% | 89.0% | 89.0% | 88.3% | -0.7% |
| **`@10`** | `Doc Hit@10` | 97.0% | **99.0%** | 96.0% | 96.0% | **99.0%** | **+3.0%** |
| | `Doc Recall@10` | 92.4% | **95.9%** | 93.0% | 93.0% | 93.1% | +0.1% |
| | `Doc MRR@10` | 0.8765 | 0.9139 | 0.9035 | 0.9035 | **0.9209** | **+0.0174** |

> **Kết luận tổng quan:**
> - **Reranker (`bge-reranker-v2-m3`)** mang lại cú nhảy mạnh nhất ở Top-1/Top-3 (`Doc Hit@1` +7.0%, `Chunk Recall@3` +6.4%, `Chunk NDCG@3` +0.0603).
> - **Bật thêm `QueryRewrite` + `HyDE` (V4)** gần như không thay đổi chất lượng so với V3 (`NDCG@10`: `0.7201` vs `0.7202`), vì Reranker chấm lại bằng câu hỏi gốc.
> - **V5 (tách 4 API theo stage + conditional `MultiDoc` diversity cap `max_per_doc=3`):**
>   - **Đạt đỉnh mới ở độ phủ Top-5 và thứ hạng tài liệu:** `Chunk Hit@5` lên **`94.0%`** (+2.0% so với V4 & V2), `Chunk Recall@5` lên **`71.3%`** (vượt V4 `71.2%`), `Doc Hit@5` lên **`97.0%`** (+4.0%), `Doc Hit@10` đạt **`99.0%`**, và `Doc MRR@10` đạt **`0.9209`** (cao nhất mọi phiên bản). `Q02`, `Q15`, `Q51` đều thoát trượt `@10`.
>   - **Điểm còn kéo xuống (`Hit@1 = 67%`, `Recall@10 = 78.6%`):** `Versioned Policy Logic` có `Doc Recall@5 = 50.0%` (chỉ lấy được 1 trong 2 bản `v1/v2`, khiến `Q52` trượt và `Recall@5` nhóm này chỉ `29.2%`), cùng 3 câu gốc chưa sửa dữ liệu (`Q16`, `Q30`, `Q65`).

---

## 3. Thống kê theo nhóm câu hỏi (`@5`) — Nhóm nào đang kéo điểm xuống?

Trung bình toàn cục ở V4 (`Chunk@5`): **`Hit@5 = 92.0%`**, **`Recall@5 = 71.2%`**, **`MRR@5 = 0.782`**.
*(Cột **Tác động kéo Recall** = `(Recall_nhóm - Recall_chung) * Số_câu`; số âm càng lớn nghĩa là nhóm đó kéo trung bình toàn bộ 100 câu xuống càng mạnh.)*

### A. Các nhóm có từ 2 câu trở lên (`77/100` câu — sắp xếp từ yếu đến mạnh ở V5)

| Nhóm câu hỏi | Số câu | V1 `Rec@5` | V2 `Rec@5` | V4 `Rec@5` | V5 `Rec@5` | V5 `Hit@5` | V5 `MRR@5` | V5 `Doc Hit@5` / `Rec@5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Versioned Policy Logic`** | 6 | 45.8% | **50.0%** | **50.0%** | **29.2%** | **83.3%** | 0.556 | 100.0% / 50.0% |
| **`Multi-Doc Comparison`** | 8 | 40.6% | **60.4%** | 52.1% | 50.0% | **100.0%** | 0.515 | **100.0%** / 64.6% |
| **`Evidence & Approval Workflow`** | 12 | 59.7% | 56.9% | 56.9% | **62.5%** | 91.7% | 0.736 | **100.0%** / **97.2%** |
| **`Cross-Cutting Policy`** | 12 | 54.2% | **65.3%** | **65.3%** | **65.3%** | 91.7% | **0.806** | **100.0%** / **84.7%** |
| **`Numerical Calculation`** | 12 | **76.4%** | 68.1% | 68.1% | 70.8% | **100.0%** | **0.903** | **100.0%** / **100.0%** |
| `Condition & Threshold Logic` | 16 | **78.1%** | **78.1%** | **78.1%** | **78.1%** | 93.8% | **0.813** | 93.8% / 93.8% |
| `Edge Case & Exception` | 7 | 76.2% | **83.3%** | **83.3%** | **83.3%** | **100.0%** | **0.821** | **100.0%** / **100.0%** |
| `Single-Doc Retrieval` | 4 | 62.5% | 62.5% | 75.0% | **87.5%** | **100.0%** | **0.813** | **100.0%** / **100.0%** |

### B. Các nhóm đơn câu (`23/100` câu từ bộ `sample_questions.json`)

- **4 câu đơn kéo điểm xuống ở V4:**
  - `Fee Structure Logic` (`Q16`): `Hit@5 = 0.0%`, `Recall@5 = 0.0%`, `Doc@5 = 0.0%`
  - `Edge Case & Automated Approval` (`Q30`): `Hit@5 = 0.0%`, `Recall@5 = 0.0%`, `Doc@5 = 0.0%`
  - `Cross-category Exclusions` (`Q28`): `Hit@5 = 100.0%`, `Recall@5 = 25.0%`, `MRR@5 = 0.333`, `Doc Recall@5 = 33.3%`
  - `Multi-Chunk Synthesis`: `Hit@5 = 100.0%`, `Recall@5 = 66.7%`, `MRR@5 = 1.000`
- **19 câu đơn còn lại đều đạt tối đa `100.0%` (`Hit@5 = 100%`, `Recall@5 = 100%`):** `Abuse Prevention Rules`, `Account & Security Rules`, `Condition & Progress Check`, `Conditional Matrix Logic`, `Course Live Policy`, `Discount & Policy Exclusion`, `Duplicate Payment Logic`, `Exception Cases`, `Exclusions Logic`, `Fraud & Security Logic`, `High Value Escalation Logic`, `Matrix Table Lookup`, `Money Transfer Error`, `Multi-Doc Policy Logic`, `Order Cancellation Logic`, `Policy Exception`, `Time & Status Logic`, `Time Boundary & Exclusions`, `Time Boundary & SLA Comparison`.

---

## 4. Điểm nghẽn cốt lõi ở 4 nhóm kéo điểm xuống

1. **`Evidence & Approval Workflow` (`n=12`, kéo `-1.72`):** Bị ảnh hưởng bởi lỗi OCR mất dấu tiếng Việt ở bảng hình (`35#5`, Hình 2) khiến các câu hỏi về tiêu chuẩn chứng cứ kéo nhầm sang chunk chung của từng ngành.
2. **`Multi-Doc Comparison` (`n=8`, kéo `-1.53`, `MRR@5 = 0.500`):** Khi hỏi so sánh nhiều tài liệu, tài liệu khớp từ khóa nhất chiếm nhiều slot đầu Top-5 (`Doc Recall@5` chỉ `66.7%`), đẩy các tài liệu còn lại xuống rank thấp.
3. **`Versioned Policy Logic` (`n=6`, kéo `-1.28`, `Recall@5 = 50.0%`):** `Doc Hit@5` và `Doc Recall@5` đều đạt **`100.0%`** (lấy đúng cả file `v1` lẫn `v2`), nhưng vì cần nhiều chunk từ cả 2 bản trong cùng 5 slot nên bị thiếu mảnh phụ (hoặc phần bảng ví dụ `#9/#10` chiếm chỗ phần thân `#4/#5`).
4. **`Cross-Cutting Policy` (`n=12`, kéo `-0.72`):** Gộp chính sách chung (`33..40`) với chính sách ngành (`01..20`); khi chỉ có 5 slot, các chunk của tài liệu chính lấn át tài liệu chéo.

---

## 5. Các câu hỏi trượt `Chunk@10` (V2: 3 câu | V3 & V4: 5 câu | V5: 4 câu)

| Câu hỏi | Phiên bản bị trượt | Trạng thái Doc@10 | Chunk bị thiếu | Nguyên nhân gốc rễ |
| :--- | :---: | :---: | :--- | :--- |
| **`Q02`** | V3, V4 *(V5 đã pass ở rank 8)* | `doc HIT` (V5) | `01_...#6` | `01_...#4` lọt lại rank 8. |
| **`Q15`** | V3, V4 *(V5 đã pass ở rank 5)* | `doc HIT` (V5) | `01#1`, `08#1` | Nhờ `MultiDoc` cap `3`, `03#1` lọt lại Top-5. |
| **`Q16`** | V2, V3, V4, V5 | `doc MISS` | `01_thuong_mai_dien_tu_hang_hoa.pdf#6` | `27_v1`/`28_v2` vẫn chiếm Top slots thay cho `01_...`. |
| **`Q30`** | V2, V3, V4, V5 | `doc HIT` (`0.33`) | `01#6`, `07#3/#5`, `09#3/#5` | Câu hỏi gốc hỏi chung *"Những trường hợp nào sau đây..."* nhưng không nêu tên 3 ngành `01/07/09`, nên retriever ưu tiên file `35_...`. |
| **`Q52`** | **V5** *(Q51 đã pass ở rank 3)* | `doc HIT` (`0.50`) | `27_v1#4/#5`, `28_v2#4/#5` | Nâng cap `2 → 3` đã cứu được `Q51` (rank 3), nhưng `Q52` vẫn bị các chunk ví dụ cuối file chiếm trước và thiếu 1 trong 2 bản `v1/v2`. |
| **`Q65`** | V2, V3, V4, V5 | `doc HIT` | `35_...#2`, `35_...#3` *(thực tế là `#5`)* | Bảng ảnh `35#5` bị lỗi OCR mất dấu nặng; ngoài ra nhãn `Q65` cần trỏ về `35#5`. |

---

## 6. Đề xuất cho vòng tối ưu tiếp theo (V5+)

1. **Làm sạch trạng thái publish của tài liệu hết hiệu lực (`27_v1`, `29_v1`):** Retire hoặc lọc bản cũ theo `DocumentVersionService` để bỏ nhiễu ở `Q02`, `Q15`, `Q16`.
2. **Khắc phục OCR bảng/hình khi ingest (`35#5`):** Cứu trực tiếp nhóm kéo điểm nhiều nhất (`Evidence & Approval Workflow`).
3. **Thử giới hạn chunk tối đa mỗi `doc_id` (diversity cap, ví dụ tối đa 2 chunk/`doc_id` khi trả Top-10):** Tránh 1 file chiếm hết Top-K ở 3 nhóm `Multi-Doc Comparison`, `Versioned Policy Logic`, và `Cross-Cutting Policy`.
4. **Cấu hình khuyến nghị cho production hiện tại:** Dùng **V2 (Hybrid + Reranker)** kèm `QueryClassifier` + `GraphRag` nếu tầng sinh câu trả lời dùng `graph_documents`, **không cần bật `HyDE` và `QueryRewrite`** cho câu hỏi đơn lẻ.
