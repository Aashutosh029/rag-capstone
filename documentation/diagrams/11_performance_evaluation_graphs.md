# Performance Evaluation & Benchmark Results

## 1. Overview
This document consolidates the empirical evaluation results obtained across the implemented **Kora Hybrid RAG System**. All data, tables, and graph structures presented here are derived directly from empirical benchmark logs in `eval_results/evaluation_results.json`, `eval/results/*.json`, and `eval/baseline_performance_timing.log`.

The system has been evaluated along three distinct empirical axes:
1. **BEIR SciFact Corpus IR Benchmark** ($N=300$ scientific queries): Evaluating Dense vs. Sparse vs. Hybrid RRF retrieval performance.
2. **Grounding Corpus Benchmark (Phase 8)** ($N=19$ QA pairs across 5 arXiv grounding papers): Evaluating Faithfulness lift and negative refusal rates with Cross-Encoder Reranking ON vs. OFF.
3. **End-to-End Latency & Stage Profiling**: Detailed execution breakdown across query embedding, dense HNSW retrieval, sparse dot-product scoring, cross-encoder CPU reranking, and Groq Cloud generation.

---

## 2. Empirical Benchmark Results

### 2.1 BEIR SciFact Multi-Modal Retrieval Benchmark ($N=300$ Queries)
Evaluated across 2,024 ingested scientific documents from the BEIR SciFact benchmark comparing pure dense vector retrieval, pure learned sparse lexical retrieval, and hybrid Reciprocal Rank Fusion (RRF).

*(Source: `eval_results/evaluation_results.json`)*

| Retrieval Strategy | Recall@5 | Recall@10 | MRR (Mean Reciprocal Rank) | nDCG@5 | nDCG@10 |
|---|---|---|---|---|---|
| **Dense Only** (`BAAI/bge-m3` HNSW) | 0.6764 (67.6%) | 0.7601 (76.0%) | 0.6121 | 0.6096 | 0.6389 |
| **Sparse Only** (`bge-m3` Lexical JSONB) | 0.7110 (71.1%) | 0.7838 (78.4%) | 0.6067 | 0.6174 | 0.6420 |
| **Hybrid (Dense + Sparse RRF)** | **0.7410 (74.1%)** | **0.8128 (81.3%)** | **0.6335** | **0.6470** | **0.6716** |
| **Hybrid Lift vs. Pure Dense** | **+6.46%** | **+5.27%** | **+2.14%** | **+3.74%** | **+3.27%** |

#### Key Academic Finding:
Learned sparse lexical matching outperforms dense retrieval on scientific terminology (Recall@5 of 0.711 vs 0.676). Combining both channels through Reciprocal Rank Fusion ($k=60$) achieves the superior score of **0.7410 Recall@5** and **0.8128 Recall@10**, demonstrating that dense and sparse channels retrieve complementary candidate sets.

```mermaid
xychart-beta
    title "SciFact Retrieval Performance: Dense vs Sparse vs Hybrid (N=300)"
    x-axis ["Recall@5", "Recall@10", "MRR", "nDCG@5", "nDCG@10"]
    y-axis "Score (0.0 to 1.0)" 0.5 --> 0.9
    bar [0.676, 0.760, 0.612, 0.610, 0.639]
    bar [0.711, 0.784, 0.607, 0.617, 0.642]
    bar [0.741, 0.813, 0.634, 0.647, 0.672]
```
*(Legend: Bar 1 = Dense, Bar 2 = Sparse, Bar 3 = Hybrid RRF)*

---

### 2.2 Active Grounding Corpus Faithfulness & Refusal Benchmark (Phase 8)
Evaluated across 19 queries (15 positive ground-truth questions and 4 out-of-scope negative constraint questions) across 5 arXiv grounding papers (`Irany2026`, `Yu2024`, `Wallat2024`, `Song2026`, `Caruzzo2026`).

*(Source: `eval/results/session_metrics_rerank_on.json` & `session_metrics_rerank_off.json`)*

| Evaluation Metric | Rerank ON (`top_n=8`, `k=5`) | Rerank OFF (Raw RRF `k=5`) | Impact / Analytical Rationale |
|---|---|---|---|
| **Negative Refusal Rate** | **100.0% (4/4)** | **100.0% (4/4)** | Zero information leakage across isolated sessions. |
| **Blended Faithfulness** (All 15 pairs) | **0.8033 (80.3%)** | **0.7553 (75.5%)** | **+4.80% Lift** achieved via cross-encoder reranking. |
| **Answered-Only Faithfulness** | **0.8610 (86.1%)** | **0.8710 (87.1%)** | Answers provided with sufficient context are highly grounded. |
| **Median End-to-End Latency** | **26.7s** | **~2.1s** | Trade-off: High-accuracy cross-encoder CPU inference. |

#### Key Academic Finding:
The **+4.80% lift in blended faithfulness** is driven almost entirely by **false-refusal prevention**. When reranking is disabled, critical evidence passages occasionally occupy ranks 6–8 in raw RRF, falling outside the top-5 context window. The cross-encoder promotes these vital passages into the top-5 window, allowing the LLM to synthesize fully grounded answers rather than refusing.

```mermaid
xychart-beta
    title "Ablation Study: Cross-Encoder Reranking ON vs OFF"
    x-axis ["Blended Faithfulness", "Answered Faithfulness", "Refusal Rate"]
    y-axis "Percentage / Ratio" 0.6 --> 1.0
    bar [0.803, 0.861, 1.000]
    bar [0.755, 0.871, 1.000]
```
*(Legend: Bar 1 = Reranking ON, Bar 2 = Reranking OFF)*

---

### 2.3 Historical Retrieval Baseline (Phase 5)
Historical 25-query evaluation testing the transition from raw RRF candidates to post-rerank cross-encoder output:

| Metric | Pre-Rerank (Raw RRF) | Post-Rerank (Cross-Encoder) | Delta |
|---|---|---|---|
| **Recall@5** | 0.880 | **0.960** | **+8.0%** |
| **MRR** | 0.742 | **0.891** | **+14.9%** |
| **nDCG@5** | 0.812 | **0.934** | **+12.2%** |

---

### 2.4 End-to-End Latency Breakdown & Computational Profiling
Profiled on 8-core CPU hardware with multi-threading enabled (`torch.set_num_threads(8)`):

| Subsystem Stage | Median Latency | Share (%) | Execution Location |
|---|---|---|---|
| **Query Embedding** (`bge-m3` dense + sparse) | 0.082s | 0.31% | In-Memory CPU Singleton |
| **Dense HNSW Retrieval** (`pgvector`) | 0.015s | 0.06% | PostgreSQL Engine |
| **Sparse Fetch & Dot Product** | 0.366s | 1.37% | In-Memory Python |
| **Reciprocal Rank Fusion (RRF)** | 0.001s | 0.004% | Python Logic |
| **Fetch Chunk Metadata** | 0.002s | 0.007% | PostgreSQL Engine |
| **Subtotal: Hybrid Retrieval** | **0.466s** | **1.75%** | **Hybrid DB / Local** |
| **Cross-Encoder Reranking** (`top_n=8`) | **24.700s** | **92.51%** | **Local CPU Inference** |
| **Prompt Construction** | 0.001s | 0.004% | Local Python |
| **Groq Cloud LLM Generation** | **1.500s** | **5.62%** | **Groq Cloud API** |
| **Total End-to-End Query Latency** | **~26.7s** | **100.0%** | **Full Pipeline** |

```mermaid
flowchart LR
    %% Profiling Visualization
    subgraph FastStages ["Fast Pipeline Stages (< 2s)"]
        A["1. Query Embed\n0.082s"] --> B["2. Dense HNSW\n0.015s"]
        B --> C["3. Sparse Score\n0.366s"]
        C --> D["4. RRF Fusion\n0.001s"]
        D --> E["5. Groq Cloud LLM\n1.500s"]
    end

    subgraph Bottleneck ["Dominant Computational Cost (92.5%)"]
        F["Cross-Encoder CPU Reranker\n(BAAI/bge-reranker-v2-m3)\n~24.7s on 8-Core CPU"]
    end

    FastStages -.-> Bottleneck
```

---

## 3. Evaluation Replication Guide

To independently verify and reproduce these benchmark metrics:

```bash
# 1. Run full session faithfulness and refusal benchmark (19 QA pairs):
python -m src.eval.generation_eval

# 2. Run ablation benchmark with Cross-Encoder disabled:
# In .env set: RERANK_ENABLED=false
python -m src.eval.generation_eval

# 3. Inspect raw output metrics:
cat eval/results/session_metrics_rerank_on.json
cat eval/results/session_metrics_rerank_off.json
cat eval_results/evaluation_results.json
```
