# Stage B Correctness Gate Report

**Date:** 2026-09-05  
**Author:** Automated Verification (Antigravity IDE)  
**Scope:** Verification of P7 fixes, existing test scripts, security-question route shape, and known issue cataloging.

---

## 1. P7 Fixes Verification

### a. Auth Gate: **PASS**
- **Requirements:** Confirm the chat/sidebar UI does NOT render before a valid JWT is present; hitting routes/APIs without a token yields 401/redirect, not a silent pass-through.
- **Code Locations:**
  - Frontend UI gate: [`src/ui/app.py:1130-1434`](file:///d:/Github/rag-capstone/src/ui/app.py#L1130-L1434)
  - API Auth Dependency: [`src/auth/dependencies.py:13-21`](file:///d:/Github/rag-capstone/src/auth/dependencies.py#L13-L21)
  - Route Protections: [`src/api/routes/chat.py:165`](file:///d:/Github/rag-capstone/src/api/routes/chat.py#L165), [`src/api/routes/ingest.py:23`](file:///d:/Github/rag-capstone/src/api/routes/ingest.py#L23), [`src/api/routes/sessions.py`](file:///d:/Github/rag-capstone/src/api/routes/sessions.py)
- **Evidence:**
  1. **UI Execution Halt:** In `src/ui/app.py`, `is_authed = bool(st.session_state.get("access_token"))`. When unauthenticated, the application renders only the Sign In / Create Account / Reset Password cards and immediately calls `st.stop()` at line 1433:
     ```python
     st.stop()  # Nothing below renders for unauthenticated users — sidebar included.
     ```
     The sidebar, corpus selector, chat history, and query inputs never execute or render without a valid access token in session state.
  2. **API 401 Enforcement:** Direct programmatic verification against the FastAPI application without authorization headers yielded immediate HTTP 401 errors:
     - `POST /query` → `401 {'detail': 'Not authenticated'}`
     - `POST /ingest` → `401 {'detail': 'Not authenticated'}`
     - `GET /history` → `401 {'detail': 'Not authenticated'}`

---

### b. arXiv Ingestion: **PASS**
- **Requirements:** Submit an arXiv `/abs/` URL to the ingest endpoint and confirm it either ingests correctly or fails with a clear, visible error (no silent no-op).
- **Code Locations:**
  - URL Normalization & Scraping: [`src/ingest/fetch.py:30-43`](file:///d:/Github/rag-capstone/src/ingest/fetch.py#L30-L43)
  - Ingestion Pipeline: [`src/ingest/url_ingest.py:100-326`](file:///d:/Github/rag-capstone/src/ingest/url_ingest.py)
  - API Route: [`src/api/routes/ingest.py:22-42`](file:///d:/Github/rag-capstone/src/api/routes/ingest.py#L22-L42)
- **Evidence:**
  1. **Live arXiv Abstract Ingestion:** Submitted `https://arxiv.org/abs/2307.09288` (Llama 2 paper) to `POST /ingest` under an authenticated session:
     - The regex in `fetch.py` converted `arxiv.org/abs/2307.09288` → `https://arxiv.org/html/2307.09288`.
     - Trafilatura fetched HTML, extracted title and markdown, and the chunker split it into 230 chunks.
     - BGE-M3 embedded the chunks and committed them to PostgreSQL with full sparse JSONB weights and dense vector embeddings.
     - Response:
       ```json
       {
         "ingested": [
           {
             "url": "https://arxiv.org/html/2307.09288",
             "title": "Llama 2: Open Foundation and Fine-Tuned Chat Models",
             "n_chunks": 230,
             "status": "ok",
             "error": null,
             "error_type": null
           }
         ],
         "failed": [],
         "total_chunks": 230
       }
       ```
  2. **Explicit Error Visibility on Invalid arXiv URL:** Submitted an invalid abstract URL `https://arxiv.org/abs/9999.99999` to `ingest_urls`:
     - Returned explicit, non-silent error payload:
       ```json
       {
         "ingested": [],
         "failed": [
           {
             "url": "https://arxiv.org/abs/9999.99999",
             "title": null,
             "n_chunks": 0,
             "status": "error",
             "error": "Failed to fetch content from URL: https://arxiv.org/html/9999.99999",
             "error_type": "transient"
           }
         ]
       }
       ```

---

### c. Drag-and-Drop File Upload: **FAIL (Not Implemented)**
- **Requirements:** Confirm file upload UI component is wired to `POST /ingest` (trace code path, not visual mock).
- **Code Locations:** [`src/ui/app.py:1980-2115`](file:///d:/Github/rag-capstone/src/ui/app.py#L1980-L2115), [`src/api/routes/ingest.py`](file:///d:/Github/rag-capstone/src/api/routes/ingest.py)
- **Evidence:**
  1. The Ingest page in `src/ui/app.py` only renders a URL text input:
     ```python
     with st.form("ingest_form", clear_on_submit=True):
         url_input = st.text_input("Source URL", placeholder="https://arxiv.org/abs/2307.09288", ...)
         ingest_submitted = st.form_submit_button("⬆ Ingest URL", type="primary", ...)
     ```
  2. No `st.file_uploader` component exists anywhere in the codebase (0 matches for `st.file_uploader` in `src/`).
  3. The backend endpoint `POST /ingest` strictly accepts `IngestRequest(urls: list[str], session_id: str)` and has no multipart/form-data handler for binary file ingestion.
  4. Although descriptive copy at `src/ui/app.py` line 1987 states *"Upload documents into this session"*, document ingestion is purely URL-driven. File drag-and-drop is currently unimplemented.

---

## 2. Existing Test Scripts (Verbatim Execution)

### Script 1: `python -m unittest test_generation_fallback.py -v`
- **Result:** **FAILED (File Deleted in Prior Architecture Decision)**
- **Verbatim Output:**
```
test_generation_fallback (unittest.loader._FailedTest.test_generation_fallback) ... ERROR

======================================================================
ERROR: test_generation_fallback (unittest.loader._FailedTest.test_generation_fallback)
----------------------------------------------------------------------
ImportError: Failed to import test module: test_generation_fallback
Traceback (most recent call last):
  File "C:\Users\aashu\AppData\Local\Programs\Python\Python311\Lib\unittest\loader.py", line 162, in loadTestsFromName
    module = __import__(module_name)
             ^^^^^^^^^^^^^^^^^^^^^^^
ModuleNotFoundError: No module named 'test_generation_fallback'

----------------------------------------------------------------------
Ran 1 test in 0.000s

FAILED (errors=1)
```
- **Context:** As documented in `DECISIONS.md` under *"[P8 Architecture] Ollama Elimination and Groq Cloud Consolidation"*, local Ollama fallback and its associated tests were deleted from the tree in favor of Groq Cloud generation (`test_generation.py`).

---

### Script 2: `python test_refusal.py`
- **Result:** **PASSED (100% Correct Refusal)**
- **Verbatim Output:**
```
Backend: Groq | Model: openai/gpt-oss-20b

--- Refusal Test 1: How do I deploy FastAPI to AWS Lambda with a custom VPC?
[TIMING] embed_query: 12.003s
[TIMING] dense_search: 0.018s  (0 results)
[TIMING] sparse_fetch_db: 0.001s  (0 chunk vectors fetched)
[TIMING] sparse_score_python: 0.000s  (0 dot-products)
[TIMING] rrf_fuse: 0.0000s
[TIMING] fetch_chunk_details: 0.000s  (0 rows)
Answer: I don't have enough information in the provided documentation to answer this.
Sources: []
Refused correctly: YES

--- Refusal Test 2: What is the recommended way to set up Kubernetes autoscaling for a FastAPI app?
[TIMING] embed_query: 0.492s
[TIMING] dense_search: 0.011s  (0 results)
[TIMING] sparse_fetch_db: 0.001s  (0 chunk vectors fetched)
[TIMING] sparse_score_python: 0.000s  (0 dot-products)
[TIMING] rrf_fuse: 0.0000s
[TIMING] fetch_chunk_details: 0.000s  (0 rows)
Answer: I don't have enough information in the provided documentation to answer this.
Sources: []
Refused correctly: YES
```

---

### Script 3: `python test_phase3_smoke.py`
- **Result:** **EXECUTED WITHOUT ERROR — ALL 3 QUERIES REFUSED (DATASET/ROUTING MISMATCH)**
- **Verbatim Output:**
```
Backend: Groq | Model: openai/gpt-oss-20b

--- Q1: How do you declare a path parameter in FastAPI?
Fetching 30 files:   0%|          | 0/30 [00:00<?, ?it/s]Fetching 30 files: 100%|##########| 30/30 [00:00<00:00, 1955.99it/s]
You're using a XLMRobertaTokenizerFast tokenizer. Please note that with a fast tokenizer, using the `__call__` method is faster than using a method to encode the text followed by a call to the `pad` method to get a padded encoding.
[TIMING] embed_query: 5.053s
[TIMING] dense_search: 0.011s  (0 results)
[TIMING] sparse_fetch_db: 0.001s  (0 chunk vectors fetched)
[TIMING] sparse_score_python: 0.000s  (0 dot-products)
[TIMING] rrf_fuse: 0.0000s
[TIMING] fetch_chunk_details: 0.000s  (0 rows)
Answer (5.1s): I don't have enough information in the provided documentation to answer this.
Sources: []
Expected (reference): By using a function parameter with the same name as the path variable in the route string. For example, @app.get('/items/{item_id}') def read_item(item_id): return {'item_id': item_id}. The value of the path parameter will be passed to the function as that argument.

--- Q2: What happens when you add a type annotation to a path parameter in FastAPI?
[TIMING] embed_query: 0.441s
[TIMING] dense_search: 0.009s  (0 results)
[TIMING] sparse_fetch_db: 0.001s  (0 chunk vectors fetched)
[TIMING] sparse_score_python: 0.000s  (0 dot-products)
[TIMING] rrf_fuse: 0.0000s
[TIMING] fetch_chunk_details: 0.000s  (0 rows)
Answer (0.5s): I don't have enough information in the provided documentation to answer this.
Sources: []
Expected (reference): FastAPI performs automatic data conversion (parsing) and data validation. For example, declaring item_id: int will convert the path string to an integer, and return a 422 validation error if the value cannot be parsed as an integer.

--- Q3: How are query parameters defined in FastAPI?
[TIMING] embed_query: 0.483s
[TIMING] dense_search: 0.010s  (0 results)
[TIMING] sparse_fetch_db: 0.000s  (0 chunk vectors fetched)
[TIMING] sparse_score_python: 0.000s  (0 dot-products)
[TIMING] rrf_fuse: 0.0000s
[TIMING] fetch_chunk_details: 0.000s  (0 rows)
Answer (0.5s): I don't have enough information in the provided documentation to answer this.
Sources: []
Expected (reference): Function parameters that are not part of the path parameters are automatically interpreted as query parameters. They can have default values (making them optional) and are converted and validated against their declared Python types.
```
- **Context & Diagnosis:** `test_phase3_smoke.py` queries `eval/qa_pairs.jsonl` (questions regarding FastAPI documentation) with `session_id=None`. As recorded in `DECISIONS.md` (*"[P7] Base corpus removed from active deployment — full pivot to research-paper domain"*), the base corpus was cleared when Kora migrated to arXiv research papers. Finding 0 matching chunks in the base corpus, the retrieval pipeline correctly executed the zero-chunk refusal path.

---

## 3. Security-Question Route Resolution

### Empirical Route Probe
Tested both route shapes against the FastAPI application:
1. `GET /auth/security-question?identifier=testsq_user`:
   - **Status:** `200 OK`
   - **Response:** `{"question": "What is your pet name?"}`
2. `GET /auth/security-question/testsq_user`:
   - **Status:** `404 Not Found`
   - **Response:** `{"detail": "Not Found"}`

### Code Implementation
- Route definition in [`src/api/routes/auth.py:155-159`](file:///d:/Github/rag-capstone/src/api/routes/auth.py#L155-L159):
  ```python
  @router.get(
      "/auth/security-question",
      response_model=SecurityQuestionResponse,
      summary="Get security question for password reset",
  )
  def get_security_question(identifier: str) -> SecurityQuestionResponse:
  ```
- Client call in UI [`src/ui/app.py:1338-1341`](file:///d:/Github/rag-capstone/src/ui/app.py#L1338-L1341):
  ```python
  resp = requests.get(
      f"{API_BASE_URL}/auth/security-question",
      params={"identifier": val},
      timeout=10,
  )
  ```

### Documentation Fix
Updated [`README.md`](file:///d:/Github/rag-capstone/README.md#L185) line 185 to match the live query-parameter shape:
```diff
-| `GET`    | `/auth/security-question/{identifier}` | Get user's security question |
+| `GET`    | `/auth/security-question?identifier={identifier}` | Get user's security question |
```

---

## 4. Other Issues Noticed (Flagged for Later Triage)

1. **Legacy Test Data in Smoke Test:** `test_phase3_smoke.py` reads from `eval/qa_pairs.jsonl` (FastAPI corpus questions) with `session_id=None`. Because the database no longer contains base corpus chunks, all queries refuse. It should be updated to point to `eval/session_qa_pairs.jsonl` using valid grounding session UUIDs from `eval/session_map.json`.
2. **Missing Drag-and-Drop Functionality:** UI copy states *"Upload documents into this session"*, but neither Streamlit file uploader nor backend multipart ingest endpoint is implemented. If file uploads are required by project specs, an endpoint and UI file dropzone will need to be introduced.
3. **Reference to Deleted Fallback Script:** References in docs or developer scripts to `test_generation_fallback.py` are obsolete following the P8 migration to Groq Cloud.
