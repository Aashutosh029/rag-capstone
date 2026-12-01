# Hybrid Retrieval & Reranking Workflow

## 1. Overview
The retrieval architecture of **Kora** combines dense semantic embeddings and sparse learned lexical representations using **Reciprocal Rank Fusion (RRF)**, followed by a **cross-encoder reranking stage**. This multi-stage retrieval strategy solves two prominent challenges in technical and scientific search:
1. **Vocabulary Mismatch**: Dense search captures high-level conceptual similarity but often fails on exact model names, mathematical symbols, acronyms, or specific function signatures.
2. **Semantic Drift & Ranking Incoherence**: Pure keyword/sparse matching lacks semantic context. RRF merges both perspectives, while the cross-encoder performs deep token-level cross-attention over top candidates.

---

## 2. Hybrid Retrieval Architecture Diagram

```mermaid
flowchart TD
    %% Styling Classes
    classDef inputStyle fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef embedStyle fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#5b21b6;
    classDef denseStyle fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef sparseStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef fusionStyle fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#991b1b;
    classDef rerankStyle fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#334155;

    %% 1. Query Input
    UserQuery["User Query String\n(e.g., 'What is the claim-level grounding accuracy?')"]:::inputStyle
    SessionID["Active session_id UUID\n(Strict Data Boundary)"]:::inputStyle

    UserQuery --> EmbedQuery["Query Encoding (BGE-M3 Singleton)\nsrc/retrieve/hybrid_retriever.py"]:::embedStyle
    SessionID --> DenseSearch
    SessionID --> SparseFetch

    %% 2. Representation Generation
    EmbedQuery --> DenseVec["1024-dim Dense Vector\n(dense_vec)"]:::denseStyle
    EmbedQuery --> SparseDict["Sparse Lexical Weights\n{token_id: weight} (sparse_vec)"]:::sparseStyle

    %% 3. Dual Retrieval Branches
    subgraph DenseBranch ["Branch A: Dense Semantic Vector Search"]
        DenseVec --> DenseSearch["PostgreSQL pgvector HNSW Query\nSELECT id, dense_vector <=> query_vec AS distance\nFROM chunks WHERE session_id IS NOT DISTINCT FROM sid\nORDER BY distance ASC LIMIT 20"]:::denseStyle
        DenseSearch --> DenseList["Dense Candidates (Top-20)\nSorted by Ascending Cosine Distance"]:::denseStyle
    end

    subgraph SparseBranch ["Branch B: Sparse Lexical Dot-Product Search"]
        SparseDict --> SparseFetch["Fetch Session Sparse Vectors (JSONB)\nSELECT id, sparse_vector FROM chunks\nWHERE session_id IS NOT DISTINCT FROM sid"]:::sparseStyle
        SparseFetch --> SparseScore["In-Memory Dot-Product Scoring (Python)\nScore = Σ (query_weight * chunk_weight)\nfor token_id in (Q ∩ D)"]:::sparseStyle
        SparseScore --> SparseList["Sparse Candidates (Top-20)\nSorted by Descending Dot Product"]:::sparseStyle
    end

    %% 4. Fusion
    DenseList --> RRF["Reciprocal Rank Fusion (RRF, k = 60)\nRRF(d) = Σ 1 / (60 + rank_m(d))\n(src/retrieve/hybrid_retriever.py)"]:::fusionStyle
    SparseList --> RRF

    RRF --> FusedList["Fused RRF Candidate Pool\n(Top-N = 8 Candidates)"]:::fusionStyle
    FusedList --> FetchContent["Fetch Chunk Content & Headings from DB\n(WHERE id = ANY(top_8_ids))"]:::fusionStyle

    %% 5. Cross-Encoder Reranking
    FetchContent --> CrossEncoder["Cross-Encoder Reranking\n(BAAI/bge-reranker-v2-m3)\nFlagReranker compute_score([query, text])\n(src/rerank/reranker.py)"]:::rerankStyle

    CrossEncoder --> RerankSort["Sort by Normalized Cross-Attention Score\nTruncate to Top-k = 5 Chunks"]:::rerankStyle

    %% 6. Decision & Output
    RerankSort --> QualityGate{"Candidate Chunks\nFound?"}:::fusionStyle

    QualityGate -- "0 Chunks" --> HardRefusal["Hard Refusal Handler\n'I don't have enough information...'\n(Bypass LLM API)"]:::inputStyle
    QualityGate -- "1 to 5 Chunks" --> ContextOutput["Top-5 Context Chunks with Badges\n- Rerank Score ≥ 0.75: ✓ High Confidence\n- Rerank Score < 0.75: ⚠ Medium Confidence"]:::rerankStyle

    ContextOutput --> PromptBuilder["Forward to Prompt Builder & Groq LLM\n(src/generate/prompt_builder.py)"]:::rerankStyle
```

---

## 3. Detailed Algorithmic Mechanics

### 3.1 Representation: Dense + Sparse (`BAAI/bge-m3`)
Both channels are produced in a single forward pass by `BAAI/bge-m3`:
- **Dense Representation**: 1024-dimensional continuous vector capturing deep semantic and topical similarity.
- **Sparse Representation**: Learned lexical token weights over the model's vocabulary (similar to SPLADE). Unlike standard BM25 which relies strictly on exact surface frequency, BGE-M3 learned sparse weights assign higher importance to domain-specific keywords and expand synonyms.

### 3.2 Dense Search Branch (PostgreSQL HNSW)
- **Vector Operator**: The `<=>` operator computes cosine distance:
  $$\text{Cosine Distance}(u, v) = 1 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$
- **Index Acceleration**: Queries traverse an HNSW index created using `vector_cosine_ops`.
- **SQL Execution**:
  ```sql
  SELECT id, dense_vector <=> %s::vector AS distance
  FROM chunks
  WHERE session_id IS NOT DISTINCT FROM %s
  ORDER BY distance ASC
  LIMIT 20;
  ```
- Uses `IS NOT DISTINCT FROM` so that `session_id = NULL` safely retrieves shared base corpora without crashing standard SQL null equality.

### 3.3 Sparse Search Branch (In-Memory Dot Product)
- Sparse dictionaries are stored in PostgreSQL as `jsonb` (`{"token_id": weight}`).
- All sparse vectors for the targeted session are fetched into memory.
- For each chunk $d$, the dot product against query $q$ is calculated by iterating over the smaller dictionary:
  $$\text{Score}_{\text{sparse}}(q, d) = \sum_{t \in q \cap d} w_q(t) \cdot w_d(t)$$
- The top-20 chunks with highest dot products are retained.

### 3.4 Reciprocal Rank Fusion (RRF)
Directly combining dense cosine scores (range $[0, 2]$) and sparse dot products (arbitrary positive values) via weighted linear combination requires fragile score normalization. Kora instead applies **Reciprocal Rank Fusion**:
$$RRF(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + r_m(d)}$$
- Constant $k = 60$ (established standard from Cormack et al., 2009).
- $r_m(d)$ is the 1-based rank of chunk $d$ in retrieval mode $m$. If a document is absent from a mode's top-20 list, its rank contribution for that mode is 0.

### 3.5 Cross-Encoder Reranking Optimization (`RERANK_TOP_N = 8`)
- **Model**: `BAAI/bge-reranker-v2-m3` using cross-attention.
- **Latency Optimization Decision**: In early development, passing $N = 15$ candidates to the cross-encoder resulted in ~46 seconds latency on CPU. Systematic profiling proved that reducing candidate pool size to $N = 8$ reduced CPU latency by ~50% (down to ~24.7s) with **zero degradation in retrieval recall or MRR**.
- **Top-k Output**: The top-5 reranked chunks ($k=5$) are delivered to the prompt constructor.

### 3.6 Grounding Confidence Badging
The cross-encoder scores are mapped to user-facing badges in the UI:
- **`✓ High`**: Cross-encoder score $\ge 0.75$ (strong textual entailment).
- **`⚠ Medium`**: Cross-encoder score $< 0.75$ (partial evidence match).
