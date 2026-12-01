# Document Ingestion Workflow

## 1. Overview
The **Kora Document Ingestion Subsystem** (`src/ingest/` and `src/chunk/`) automates the acquisition, normalization, parsing, chunking, representation, and atomic persistence of scientific literature and web technical documentation.

Unlike conventional RAG systems that rely on error-prone client-side PDF parsers, Kora utilizes direct **multi-URL ingestion** (up to 3 URLs concurrently) targeting the semantic HTML endpoints of arXiv papers and technical documentation sites. This approach preserves semantic heading hierarchies, table formatting, and mathematical equations while completely bypassing PDF parsing overhead.

---

## 2. Ingestion Pipeline Workflow Diagram

```mermaid
flowchart TD
    %% Styling Classes
    classDef startStyle fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef checkStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef processStyle fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef errorStyle fill:#fee2e2,stroke:#dc2626,stroke-width:1.5px,color:#991b1b;
    classDef dbStyle fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#5b21b6;

    %% Step 1: Input
    InputURLs(["1. User Submits URLs (1 to 3 URLs)\nvia Ingest UI or POST /ingest"]):::startStyle --> ValidateList{"Length ≤ 3 and\nValid URL Strings?"}:::checkStyle

    ValidateList -- No --> InputErr["Raise HTTP 400 Bad Request\n'Maximum 3 URLs allowed'"]:::errorStyle
    ValidateList -- Yes --> BatchLoop["Batch Loop: Process Each URL\n(src/ingest/url_ingest.py)"]:::processStyle

    %% Step 2: Normalization
    BatchLoop --> Normalize["2. Normalize URL\narXiv abs/ or pdf/ -> /html/ endpoint\n(src/ingest/fetch.py)"]:::processStyle

    %% Step 3: Security Validation
    Normalize --> SSRFCheck{"3. SSRF Security Validation\n(Protocol, Port & IP Check)"}:::checkStyle
    SSRFCheck -- "Invalid: HTTP, Non-443, Private IP,\nLoopback, or Reserved Range" --> FetchErr["Raise FetchError\n'Private/Reserved addresses disallowed'"]:::errorStyle
    SSRFCheck -- "Valid Public HTTPS URL" --> FetchHTML["4. Fetch HTML Content over HTTPS\n(httpx, 15s timeout, max 5 redirects)"]:::processStyle

    %% Step 4: Extraction
    FetchHTML --> ExtractContent["5. Semantic Extraction (Trafilatura)\n- Extract Metadata Title\n- Convert HTML to Markdown\n- Strip Residual Tag Artifacts"]:::processStyle
    ExtractContent --> EmptyCheck{"Extractable Text\nFound?"}:::checkStyle
    EmptyCheck -- No --> EmptyErr["Raise EmptyContentError\n'JS-only or paywall page'"]:::errorStyle

    %% Step 5: Heading Split & Token Window
    EmptyCheck -- Yes --> HeadingSplit["6. Heading-Based Splitting (src/chunk/splitter.py)\n- Split on Markdown headers (#, ##, ###)\n- Measure tokens via tiktoken (cl100k_base)"]:::processStyle
    HeadingSplit --> SizeCheck{"Section Token Length\n> 300 Tokens?"}:::checkStyle
    SizeCheck -- Yes --> SlidingWindow["Apply Sliding Window Fallback\n- max_tokens = 300\n- overlap_tokens = 50\n- Preserve full parent_text"]:::processStyle
    SizeCheck -- No --> KeepSection["Keep Discrete Section Chunk\n- chunk_text = body\n- parent_text = body"]:::processStyle

    SlidingWindow --> MergeChunks["Assemble Candidate Chunks"]:::processStyle
    KeepSection --> MergeChunks

    %% Step 6: Utility Filter
    MergeChunks --> FilterJunk["7. Low-Utility Section Filtering\nDiscard headings matching:\nReferences, Bibliography, Acknowledgment,\nFunding, Declarations\n(Keep Appendix)"]:::processStyle
    FilterJunk --> ChunksExist{"Any Chunks\nRemaining?"}:::checkStyle
    ChunksExist -- No --> FilterErr["Raise EmptyContentError\n'All chunks filtered out'"]:::errorStyle

    %% Step 7: Embedding
    ChunksExist -- Yes --> EmbedPass["8. In-Memory Vectorization (BGE-M3 Singleton)\n- Batch size = 8, Max length = 512\n- Compute 1024-dim Dense Vectors\n- Compute Sparse Lexical Weight Dictionaries"]:::processStyle

    %% Step 8: Atomic Transaction
    EmbedPass --> PreDBCheck{"9. Pre-Check Database\nURL already in session?"}:::checkStyle
    PreDBCheck -- Yes --> AlreadyErr["Raise _AlreadyIngestedError\n'URL already exists in session'"]:::errorStyle
    PreDBCheck -- No --> AtomicTx["10. Atomic DB Transaction (src/db)"]:::dbStyle

    subgraph DBTransaction ["PostgreSQL Transaction (Single Commit)"]
        InsertDoc["INSERT INTO documents\n(filepath, doc_title, raw_content)\nON CONFLICT (filepath) DO UPDATE"]:::dbStyle
        InsertChunks["Batch INSERT INTO chunks\n(dense_vector, sparse_vector, session_id,\nheading, chunk_text, parent_text, user_id)\nON CONFLICT DO NOTHING"]:::dbStyle
        InsertDoc --> InsertChunks
    end

    AtomicTx --> DBTransaction
    DBTransaction --> TxCheck{"Transaction\nSucceeded?"}:::checkStyle
    TxCheck -- Failed --> Rollback["Execute conn.rollback()\nZero Orphaned Rows Left"]:::errorStyle
    TxCheck -- Succeeded --> Commit["Execute conn.commit()\nReturn Ingested Chunk Count"]:::processStyle

    Commit --> ReturnResult(["Return IngestResponse\n(ingested: [URL, n_chunks], failed: [])"]):::startStyle
    FetchErr --> Rollback
    EmptyErr --> Rollback
    FilterErr --> Rollback
    AlreadyErr --> ReturnResult
```

---

## 3. Step-by-Step Technical Implementation

### Step 1: URL Normalization (`normalize_url`)
Users frequently provide arXiv abstract links (`https://arxiv.org/abs/2401.12345`) or PDF links (`https://arxiv.org/pdf/2401.12345`). The normalizer uses regular expressions to convert these into official arXiv HTML endpoints:
$$\text{https://arxiv.org/html/2401.12345}$$
HTML extraction preserves semantic hierarchy tags (`<h1>`–`<h6>`), LaTeX mathematical blocks (`math-display`), and formatted code blocks.

### Step 2: SSRF & Network Security Validation (`_validate_public_url`)
To prevent **Server-Side Request Forgery (SSRF)** attacks, every requested URL undergoes strict validation:
- **Protocol & Port Enforcement**: Scheme must be strictly `https://`, and destination port must be `443` (or default).
- **DNS Resolution & IP Verification**: Resolves domain names via `socket.getaddrinfo()`.
- **IP Range Filtering**: Evaluates resolved IP addresses and rejects:
  - Private IP spaces (RFC 1918: `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`)
  - Loopback addresses (`127.0.0.0/8`, `::1`)
  - Link-local and multicast addresses (`169.254.0.0/16`, `224.0.0.0/4`)
  - Carrier-grade NAT (`100.64.0.0/10`)
- **NAT64 / IPv4-Mapped IPv6 Unwrapping**: Unwraps RFC 6052 NAT64 prefixes (`64:ff9b::/96`) and IPv4-mapped IPv6 (`::ffff:0:0/96`) to inspect the underlying IPv4 address.

### Step 3: Semantic Content Extraction (`fetch_and_clean`)
- Employs `trafilatura` with `favor_recall=True`, `include_links=False`, and `include_images=False`.
- Strips any residual HTML formatting tags embedded inside terminal outputs or code fences using regex `_HTML_TAG_RE`.

### Step 4: Heading-Based Structural Chunking (`chunk_document`)
- Splits documents along structural Markdown boundaries (`# Section`, `## Subsection`, `### Sub-subsection`).
- Computes token lengths using OpenAI's `cl100k_base` tokenizer via `tiktoken`.
- **Sliding-Window Fallback**: If any individual section exceeds 300 tokens, it is split into overlapping token windows:
  $$\text{Window Size} = 300 \text{ tokens}, \quad \text{Overlap} = 50 \text{ tokens}$$
- **Chunk-to-Parent Reference**: Chunks preserve the entire parent section text in `parent_text`, ensuring that during retrieval the full context is accessible even if only a small sliding window matched the query.

### Step 5: Utility Chunk Filtering (`filter_utility_chunks`)
Scientific papers contain extensive non-informative sections that degrade retrieval precision. Chunks matching the following prefixes are pruned:
- `References`, `Bibliography`
- `Acknowledgment`, `Acknowledgement`
- `Funding`, `Conflict of Interest`, `Declarations`
*(Note: Appendix sections are intentionally preserved as they contain valuable methodology, ablation, and hyperparameter data).*

### Step 6: Atomic Two-Stage Representation and Storage
- **Memory-First Encoding**: Chunks are embedded in memory **before** initiating any database transaction. Dense 1024-dimensional vectors and sparse lexical dictionaries are generated simultaneously using `BAAI/bge-m3`.
- **Atomic Insert (`insert_session_chunks`)**:
  - The document record is upserted into `documents`.
  - All chunk vectors and text metadata are batch-inserted into `chunks` in a single SQL transaction.
  - If any failure occurs during insertion, `conn.rollback()` executes immediately, guaranteeing zero orphaned or `NULL`-vector rows.
