# SciFact Retrieval Evaluation Results

- **Dataset:** SciFact test split (`data/processed/scifact/test_queries.jsonl`)
- **Ground Truth:** BEIR SciFact qrels (`data/raw/scifact/qrels/test.tsv`)
- **Queries Evaluated in Batch:** 300
- **Evaluation Cutoffs:** Top-10 retrieved items, deduplicated by parent document external_id

## Summary Metrics Comparison

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|:---|---:|---:|---:|---:|---:|
| **1. Dense-only** | 0.6764 | 0.7601 | 0.6121 | 0.6096 | 0.6389 |
| **2. Sparse-only** | 0.7110 | 0.7838 | 0.6067 | 0.6174 | 0.6420 |
| **3. Hybrid (RRF)** | 0.7410 | 0.8128 | 0.6335 | 0.6470 | 0.6716 |

## Methodology Notes

1. **Dense Retrieval:** BGE-M3 dense embeddings (1024-dim), indexed via pgvector HNSW (`<=>` cosine distance).
2. **Sparse Retrieval:** BGE-M3 lexical weights, exact term matching via inner product.
3. **Hybrid Retrieval:** Reciprocal Rank Fusion (RRF, $k=60$) combining top dense and sparse candidate pools.
4. **Cross-Encoder Reranking:** Candidate chunks from RRF re-scored using `BAAI/bge-reranker-v2-m3`.
5. **Document Deduplication:** Because multiple chunks can belong to the same parent document, retrieved chunks are mapped to their parent document's `external_id` and deduplicated preserving rank order (best-chunk pooling) before evaluating at K=5 and K=10.