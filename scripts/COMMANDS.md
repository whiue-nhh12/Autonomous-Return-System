# Danh sách Script & Câu lệnh PowerShell thường dùng

Tài liệu tổng hợp các lệnh PowerShell hay dùng để **đánh giá Retrieval**, **đánh giá End-to-End Answer**, **test nhanh 1 câu**, **nạp/dọn tài liệu**, và **kiểm tra code**.

---

## 0. Khối biến môi trường chuẩn cho Retrieval trên CPU
*(Chạy 1 lần trong phiên PowerShell trước khi chạy eval/query để tránh timeout reranker 2s trên CPU)*

```powershell
$env:RETRIEVAL_ENABLE_QUERY_CLASSIFICATION="true"
$env:RETRIEVAL_ENABLE_QUERY_REWRITING="true"
$env:RETRIEVAL_ENABLE_HYDE="true"
$env:RETRIEVAL_RERANKER_TIMEOUT_SECONDS="60"
$env:RETRIEVAL_RERANK_CANDIDATE_COUNT="40"
```

---

## 1. Đánh giá Retrieval (`evaluation.rag.runner`)

### A. Chạy nhanh bộ Mini (30 câu) — Full Pipeline + GraphRAG Fusion
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.runner `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset_mini.json `
  --reranker on `
  --with-graph `
  --graph-fusion on `
  --max-chunks-per-doc 3 `
  --output evaluation/rag/report_mini_graph_fusion.json
```

### B. A/B Test tắt Graph-to-Chunk Fusion trên bộ Mini (30 câu)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.runner `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset_mini.json `
  --reranker on `
  --with-graph `
  --graph-fusion off `
  --max-chunks-per-doc 3 `
  --output evaluation/rag/report_mini_graph_nofusion.json
```

### C. Chạy bộ Đầy đủ (100 câu)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.runner `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset.json `
  --reranker on `
  --with-graph `
  --graph-fusion on `
  --max-chunks-per-doc 3 `
  --output evaluation/rag/report_full_pipeline.json
```

### D. Pure Retrieval (tắt `classify` / `rewrite` / `hyde`, không tốn quota LLM)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.runner `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset_mini.json `
  --reranker on `
  --disable-llm-augmentations `
  --output evaluation/rag/report_mini_pure.json
```

---

## 2. Đánh giá End-to-End Answer (`evaluation.rag.answer_eval`)

### A. Chạy thử nhanh 3 câu đầu (có GraphRAG + Judge Groq 120B)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.answer_eval `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset_mini.json `
  --max-questions 3 `
  --reranker on `
  --with-graph `
  --max-chunks-per-doc 3 `
  --judge-provider groq `
  --judge-model openai/gpt-oss-120b `
  --delay-seconds 3 `
  --output evaluation/rag/report_answer_mini_graph.json `
  --csv evaluation/rag/report_answer_mini_graph.csv
```

### B. Chạy trọn bộ Mini 30 câu (bỏ `--max-questions 3`)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.answer_eval `
  --merchant-id shopviet_default `
  --dataset evaluation/rag/golden_dataset_mini.json `
  --limit 8 `
  --k 1,3,5,8 `
  --reranker on `
  --with-graph `
  --max-chunks-per-doc 2 `
  --judge-provider groq `
  --judge-model openai/gpt-oss-120b `
  --delay-seconds 3 `
  --output evaluation/rag/report_answer_mini_graph.json `
  --csv evaluation/rag/report_answer_mini_graph.csv
```

### C. Chấm lại Offline từ JSON đã lưu (không chạy lại Retrieval/Generation)
```powershell
venv\Scripts\python.exe -B -m evaluation.rag.answer_eval `
  --from-predictions evaluation/rag/report_answer_mini_graph.json `
  --judge-provider groq `
  --judge-model openai/gpt-oss-120b `
  --delay-seconds 3 `
  --output evaluation/rag/report_answer_mini_rejudged.json `
  --csv evaluation/rag/report_answer_mini_rejudged.csv
```

---

## 3. Hỏi đáp 1 câu đơn lẻ (`scripts.query`) & Đo hiệu năng (`scripts.measure`)

```powershell
$env:RETRIEVAL_ENABLE_RERANKER="true"
$env:RETRIEVAL_MAX_CHUNKS_PER_DOC="3"

venv\Scripts\python.exe -B -m scripts.query `
  --merchant-id shopviet_default `
  --reranker on `
  --json `
  "Khách hàng mua vé máy bay hạng Standard. Nếu hủy vé trước giờ bay 30 tiếng thì mức hoàn là bao nhiêu? Nếu hãng tự hủy chuyến thì sao??"
```

### Đo hiệu năng Cold/Warm & tìm điểm nghẽn (`scripts.measure`)
```powershell
venv\Scripts\python.exe -B -m scripts.measure `
  --merchant-id shopviet_default `
  --reranker on `
  --runs 3 `
  --limit 5 `
  "Khách hàng mua vé máy bay hạng Standard. Nếu hủy vé trước giờ bay 30 tiếng thì mức hoàn là bao nhiêu? Nếu hãng tự hủy chuyến thì sao?"
```
> **Tùy chọn thêm khi cần:** `--skip-generation` (đo thuần retrieval, bỏ qua LLM trả lời), `--profile-functions --top 20` (soi hàm Python chậm nhất), hoặc `--questions-file data/sample_questions.json --max-questions 5 --json` (đo theo bộ câu hỏi mẫu).

---

## 4. Reset, Nạp dữ liệu (Ingest), Retire & Export Chunks

### A. Reset sạch toàn bộ Database & Checkpoint để Re-ingest từ đầu
*(Bắt buộc chạy khi đổi cấu trúc chunking / mapping ES / vector & index Neo4j, vì `DocumentVersionService` sẽ bỏ qua file PDF không đổi `content_hash` nếu giữ lại DB cũ)*

```powershell
# 1. Xóa 4 Docker volumes (postgres_storage, qdrant_storage, elasticsearch_storage, neo4j_storage) và dựng lại container
docker compose down -v
docker compose up -d

# 2. Kiểm tra tất cả services đã Up / Healthy trước khi chạy ingest
docker compose ps

# 3. Xóa trạng thái manifest & checkpoint GraphRAG cũ ở local
Set-Content -Path "data\published_versions.json" -Value "{}" -Encoding utf8
Remove-Item -Path "data\graph_synced_versions.json" -ErrorAction SilentlyContinue
```

### B. Re-ingest đầy đủ 40 PDF từ đầu (Giữ cả `v1` & `v2` cho Benchmark)
```powershell
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --merchant-id shopviet_default
```
> **Lưu ý:**
> - `--merchant-id shopviet_default` là tenant dự phòng cho file không có trong `generated_corpus_manifest.json` (các file có trong manifest tự lấy `merchant_id` theo manifest).
> - Không bật `--skip-expired` hay `--group-by-code` nếu bạn muốn đo lại `golden_dataset_mini.json` (vì `Q52`, `Q54` cần đối chiếu cả `v1` và `v2`).
> - Nếu đang chạy pha GraphRAG bị chạm rate-limit Groq/API, chỉ cần chạy lại **đúng lệnh trên**: script tự bỏ qua phần đã đồng bộ nhờ `data/graph_synced_versions.json` và `DocumentVersionService`.

### C. Ingest theo lô, chỉ nạp Text/Vector hoặc ép chạy lại GraphRAG
```powershell
# 1. Nạp nhanh chỉ PostgreSQL + Qdrant + Elasticsearch (bỏ qua bước LLM GraphRAG)
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --merchant-id shopviet_default `
  --skip-graph

# 2. Chạy theo dải file (ví dụ từ file thứ 21 đến file 40 theo thứ tự alphabet)
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --merchant-id shopviet_default `
  --start 21 `
  --limit 20

# 3. Ép chạy lại GraphRAG ngay cả với các version đã có trong checkpoint
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --merchant-id shopviet_default `
  --reprocess-graph `
  --graph-delay 3.0 `
  --graph-doc-delay 5.0 `
  --graph-max-retry-wait 120.0
```

### D. Nạp chế độ Production (Bỏ qua / Retire bản cũ theo manifest & gộp `doc_id` theo mã `CS-xx`)
```powershell
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --merchant-id shopviet_default `
  --group-by-code `
  --skip-expired `
  --retire-expired
```

### E. Nạp 1 file đơn lẻ (hoặc tùy chỉnh `--doc-id`, `--storage-key`, chunking, embedding model)
```powershell
# Nạp lại 1 file cụ thể với đầy đủ GraphRAG
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  "rag\data\tool\return_refund1\35_quy_dinh_chung_cu_va_luong_duyet_hoan_tra.pdf" `
  --merchant-id shopviet_default `
  --doc-id doc-cs35 `
  --storage-key "policies/35_quy_dinh_chung_cu.pdf" `
  --model BAAI/bge-m3 `
  --max-chunk-size 1000 `
  --overlap 200 `
  --reprocess-graph
```

### F. Tùy chỉnh Manifest / Bỏ qua Manifest khi ingest thư mục
```powershell
# Chỉ định file manifest riêng thay cho generated_corpus_manifest.json mặc định
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --manifest rag\data\tool\return_refund1\generated_corpus_manifest.json `
  --merchant-id shopviet_default

# Bỏ qua hoàn toàn manifest, ép toàn bộ file về chung 1 merchant_id
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  rag\data\tool\return_refund1 `
  --ignore-manifest `
  --merchant-id shopviet_default
```

### G. Retire thủ công `doc_id` & Export toàn bộ Chunks đang publish
```powershell
# Retire một hoặc nhiều doc_id khỏi PostgreSQL, Qdrant và Elasticsearch
venv\Scripts\python.exe -B -m scripts.ingest_to_storage `
  --retire-doc-id <DOC_ID_1> `
  --retire-doc-id <DOC_ID_2>

# Export toàn bộ chunk hiện đang publish ra JSON để kiểm tra metadata / text
venv\Scripts\python.exe -B -m evaluation.rag.export_chunks `
  --merchant-id shopviet_default `
  --output evaluation/rag/published_chunks.json
```

### H. Tham chiếu đầy đủ tất cả cờ của `scripts.ingest_to_storage`
| Cờ / Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `source` | *(tùy chọn nếu có `--retire-doc-id`)* | File PDF/tài liệu đơn lẻ hoặc thư mục gốc cần ingest. |
| `--merchant-id` | `None` | Tenant mặc định (bắt buộc nếu file không có trong manifest hoặc dùng `--ignore-manifest`). |
| `--manifest` | tự dò `generated_corpus_manifest.json` | Đường dẫn JSON manifest ánh xạ từng file sang `merchant_id`, `code`, `status`. |
| `--ignore-manifest` | `False` | Bỏ qua `generated_corpus_manifest.json` và áp `--merchant-id` cho mọi file. |
| `--skip-expired` | `False` | Bỏ qua file có `status` hết hiệu lực trong manifest (tránh dùng khi đo `Q52`/`Q54`). |
| `--group-by-code` | `False` | Dùng chung `doc_id` theo `code` (`CS-xx`) trong manifest để bản mới ghi đè bản cũ. |
| `--retire-doc-id` | `[]` (lặp được) | Thu hồi `doc_id` đã publish khỏi PostgreSQL, Qdrant và Elasticsearch. |
| `--retire-expired` | `False` | Tự động retire `doc_id` bản cũ của các mục hết hiệu lực trong manifest. |
| `--skip-graph` | `False` | Bỏ qua toàn bộ phân loại, trích xuất LLM và đồng bộ Neo4j (chỉ nạp Postgres + Qdrant + ES). |
| `--reprocess-graph` | `False` | Chạy lại GraphRAG ngay cả khi version đã ghi nhận trong `graph_synced_versions.json`. |
| `--graph-delay` | `3.0` | Thời gian nghỉ tối thiểu (giây) giữa các lần gọi LLM GraphRAG (`0` để tắt). |
| `--graph-doc-delay` | `5.0` | Thời gian nghỉ (giây) giữa các tài liệu sau khi chạy GraphRAG (`0` để tắt). |
| `--graph-max-retry-wait` | `120.0` | Thời gian chờ tối đa (giây) cho 1 lần retry HTTP 429 trước khi dừng an toàn. |
| `--start` | `1` | Vị trí bắt đầu (1-based) trong danh sách file đã sắp xếp. |
| `--limit` | `None` | Số lượng file tối đa xử lý trong lượt chạy hiện tại. |
| `--doc-id` | `None` | Ép `doc_id` logic cố định (chỉ áp dụng cho input 1 file đơn lẻ). |
| `--storage-key` | `None` | Ép `storage_key` lưu trong PostgreSQL (chỉ áp dụng cho input 1 file đơn lẻ). |
| `--model` | `BAAI/bge-m3` | Tên HuggingFace model hoặc đường dẫn model embedding cục bộ. |
| `--max-chunk-size` | `1000` | Kích thước tối đa của mỗi chunk (tính theo ký tự). |
| `--overlap` | `200` | Độ gối lặp giữa các đoạn khi cắt recursive fallback. |

---

## 5. Kiểm tra Code & Test (`ruff` + `pytest`)

```powershell
# Lint
venv\Scripts\ruff.exe check rag/ evaluation/ scripts/ test/

# Chạy bộ unit test RAG & Evaluation chính
venv\Scripts\python.exe -B -m pytest `
  test/test_graph_chunk_fusion.py `
  test/test_retrieval_factory.py `
  test/test_rag_evaluation.py `
  test/test_answer_eval.py `
  test/test_golden_dataset.py `
  test/test_measure.py -q
```
