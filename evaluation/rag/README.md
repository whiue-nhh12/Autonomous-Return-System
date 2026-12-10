# RAG Retrieval Evaluation (`evaluation/rag`)

Suite danh gia retrieval doc lap voi latency benchmark (`scripts/measure.py`), ho tro do **Hit@K, Recall@K, Precision@K, MRR@K, NDCG@K** o ca cap **Chunk** va **Document**.

## 1. Export danh sach chunk dang co trong Qdrant

De lay chinh xac `chunk_id` va `chunk_index` tu du lieu da publish:

```powershell
python -m evaluation.rag.export_chunks --merchant-id shopviet_default --output evaluation/rag/chunks_catalog.json
```

## 2. Dinh dang dataset danh gia

Ho tro ca file `data/sample_questions.json` hien co lan dataset gan nhan chunk. Moi cau hoi chon **mot** trong hai kieu nhan chunk (`expected_chunks` hoac `expected_chunk_ids`, khong tron chung tren cung 1 cau):

```json
[
  {
    "id": "Q01",
    "category": "Single-Doc Retrieval",
    "source_doc": "01_thuong_mai_dien_tu_hang_hoa.pdf",
    "expected_chunks": [
      {"source_doc": "01_thuong_mai_dien_tu_hang_hoa.pdf", "chunk_index": 2}
    ],
    "question": "..."
  },
  {
    "id": "Q02",
    "category": "By Chunk ID",
    "expected_chunk_ids": ["<chunk_id_1>", "<chunk_id_2>"],
    "question": "..."
  }
]
```

Hoac dung cu phap viet tat trong `expected_chunks`: `"01_thuong_mai_dien_tu_hang_hoa.pdf#2"`.

## 3. Chay danh gia

```powershell
# Chay pure text retrieval (khong can Neo4j, khong can LLM key neu tat augmentation)
python -m evaluation.rag.runner --merchant-id shopviet_default --dataset evaluation/rag/golden_dataset.json --k 1,3,5,10 --output evaluation/rag/last_report.json

# So sanh nhanh reranker ON vs OFF va co lap cac buoc goi LLM
python -m evaluation.rag.runner --merchant-id shopviet_default --dataset evaluation/rag/golden_dataset.json --reranker on --disable-llm-augmentations
```

Mac dinh runner:
- Pre-load embedding + reranker truoc khi do de tranh cold-start timeout va bao canh bao neu co cau bi reranker fallback ve RRF.
- Tat generation va Neo4j/GraphRAG (bat lai bang `--with-generation` / `--with-graph` neu can).
