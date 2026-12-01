# UI Structure & Interface Wireframes

## 1. Overview
The front-end of **Kora** is built using Streamlit (`src/ui/app.py`) with a custom-engineered CSS design system featuring flat cards, subtle borders, high contrast, and automatic system light/dark mode adaptation.

The interface consists of:
1. **An Authentication Gate** (rendered when `is_authed == False`).
2. **A Two-Column Application Shell** (rendered when `is_authed == True`):
   - **Sidebar**: Logo wordmark, 2×2 navigation grid, active corpus selector, live evaluation metrics, and user sign-out.
   - **Main Content Pane**: Switches dynamically between **Chat**, **Add Sources (Ingest)**, **History**, and **Profile**.

> **Note**: The following wireframes are structural representations derived directly from the layout, widgets, and HTML/CSS components in `src/ui/app.py`.

---

## 2. Structural Wireframes

### 2.1 View 1: Authentication Gate (Login, Registration, Password Recovery)
Rendered in a centered, floating card layout when unauthenticated.

```
+-----------------------------------------------------------------------------------+
|                                                                                   |
|                                    [ ⬡ Kora ]                                     |
|                   Hybrid RAG System for Technical Literature                      |
|                                                                                   |
|              +-----------------------------------------------------+              |
|              |      [ Sign in ]     |     [ Create account ]       |              |
|              +-----------------------------------------------------+              |
|              |                                                     |              |
|              |  Username or Email                                  |              |
|              |  [ aashutosh / user@example.com                   ] |              |
|              |                                                     |              |
|              |  Password                                           |              |
|              |  [ ••••••••••••••••••••••••••••••                 ] |              |
|              |                                                     |              |
|              |  [ Forgot password? ]                               |              |
|              |                                                     |              |
|              |  +-----------------------------------------------+  |              |
|              |  |                 Sign in  →                    |  |              |
|              |  +-----------------------------------------------+  |              |
|              |                                                     |              |
|              |  (x) Error notice appears here if auth fails        |              |
|              +-----------------------------------------------------+              |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

---

### 2.2 Application Shell & Persistent Sidebar Layout
When authenticated, the persistent sidebar renders on the left, controlling the active page and corpus.

```
+--------------------------+--------------------------------------------------------+
| ⬡ Kora                   |  MAIN WORKSPACE CANVAS                                 |
|                          |  (Renders Chat, Ingest, History, or Profile)           |
| NAVIGATION               |                                                        |
| +----------+----------+  |                                                        |
| | [💬Chat] | [⬆Ingest]|  |                                                        |
| +----------+----------+  |                                                        |
| | [🕐Hist] | [👤Prof] |  |                                                        |
| +----------+----------+  |                                                        |
| ------------------------ |                                                        |
| CORPUS                   |                                                        |
| Active session:          |                                                        |
| [ Irany2026 Paper ▼  ]   |                                                        |
|                          |                                                        |
| BENCHMARK METRICS (Live) |                                                        |
| +----------------------+ |                                                        |
| | Recall@5  |  nDCG@5  | |                                                        |
| |   0.960   |  0.934   | |                                                        |
| |-----------+----------| |                                                        |
| | Faithf.   | Refusal  | |                                                        |
| |   0.803   | 100.0%   | |                                                        |
| +----------------------+ |                                                        |
| Model: gpt-oss-20b·dev   |                                                        |
|                          |                                                        |
| ------------------------ |                                                        |
| 👤 aashutosh (Online)    |                                                        |
| [ Sign out ]             |                                                        |
+--------------------------+--------------------------------------------------------+
```

---

### 2.3 View 2: 💬 Chat & Retrieval Analysis (`page == "chat"`)
The primary conversation interface featuring real-time stage progress, citation badges, and expandable source accordions.

```
+-----------------------------------------------------------------------------------+
| ⬡ Active Corpus: Irany2026 (arXiv:2602.00123) · 43 Chunks Indexed                 |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [👤] User                                                            14:10       |
|  What three factors determine the quality of RAG-generated answers?              |
|                                                                                   |
|  -------------------------------------------------------------------------------  |
|                                                                                   |
|  [⬡] Kora   [ ✓ High Confidence ]                                     14:10       |
|                                                                                   |
|  The Irany et al. framework identifies three primary factors that determine the   |
|  quality of RAG-generated answers:                                                |
|                                                                                   |
|  1. Relevance of the retrieved evidence [Source 1]                                |
|  2. Effectiveness of evidence ranking [Source 1]                                  |
|  3. Ability to verify whether generated claims are supported by source           |
|     documents [Source 1]                                                          |
|                                                                                   |
|  ▼ [Source 1] Irany et al. (2026) > Abstract (Rerank Score: 0.892)                |
|  +-----------------------------------------------------------------------------+  |
|  | "We present a comprehensive evaluation framework for Retrieval-Augmented    |  |
|  | Generation systems focusing on three core axes: retrieval relevance,       |  |
|  | reranking fidelity, and verifiable claim grounding..."                      |  |
|  | [ View Original arXiv Paper ↗ ]                                             |  |
|  +-----------------------------------------------------------------------------+  |
|                                                                                   |
|  [ 📋 Copy to Clipboard ]   [ 🔄 Regenerate Response ]                            |
|                                                                                   |
|  -------------------------------------------------------------------------------  |
|  [●] Stage Status: Synthesizing response with Groq Cloud... (NDJSON active)       |
|                                                                                   |
+-----------------------------------------------------------------------------------+
|  [ Type your question about the selected research paper...                 ] [ ➤ ]|
+-----------------------------------------------------------------------------------+
```

---

### 2.4 View 3: ⬆ Add Sources / Ingestion (`page == "ingest"`)
Multi-URL web/arXiv paper submission with live chunk counters and per-source granular deletion.

```
+-----------------------------------------------------------------------------------+
| Add Document Sources to Session                                                   |
| Enter up to 3 arXiv paper URLs or public web documentation links:                  |
|                                                                                   |
| +-------------------------------------------------------------------------------+ |
| | https://arxiv.org/abs/2401.12345                                              | |
| | https://arxiv.org/abs/2402.67890                                              | |
| |                                                                               | |
| +-------------------------------------------------------------------------------+ |
|                                                                                   |
| Target Session Configuration:                                                     |
| ( ) Ingest into current active session                                            |
| (*) Create a new dedicated session                                                |
|                                                                                   |
| Custom Session Label (Optional):                                                  |
| [ Multimodal RAG Benchmark Study                                              ]   |
|                                                                                   |
| +-------------------------------------------------------------------------------+ |
| |                       ⬆ Ingest Sources (Max 3 URLs)                           | |
| +-------------------------------------------------------------------------------+ |
|                                                                                   |
| Indexed Sources in Current Session:                                               |
| +-------------------------------------------------------------------------------+ |
| | 📄 Paper 1: Retrieval Dynamics in Long-Context LLMs                             | |
| |    URL: https://arxiv.org/html/2401.12345  ·  48 Chunks Indexed                 | |
| |    Status: Indexed (PostgreSQL pgvector)                       [ 🗑 Delete ]    | |
| +-------------------------------------------------------------------------------+ |
| | 📄 Paper 2: Dense vs Sparse Retrieval Trade-offs                                | |
| |    URL: https://arxiv.org/html/2402.67890  ·  32 Chunks Indexed                 | |
| |    Status: Indexed (PostgreSQL pgvector)                       [ 🗑 Delete ]    | |
| +-------------------------------------------------------------------------------+ |
+-----------------------------------------------------------------------------------+
```

---

### 2.5 View 4: 🕐 Chat History (`page == "history"`)
Chronological record of user queries organized by session.

```
+-----------------------------------------------------------------------------------+
| Conversational History & Session Logs                                             |
+-----------------------------------------------------------------------------------+
|                                                                                   |
| ▼ Session: Irany2026 Grounding Paper (3 Interactions)                             |
| +-------------------------------------------------------------------------------+ |
| | 🕐 24 Nov 2026, 14:10                                                         | |
| | Q: What three factors determine the quality of RAG-generated answers?         | |
| | A: The Irany et al. framework identifies three primary factors: relevance...  | |
| | Source: https://arxiv.org/html/2602.00123                                     | |
| +-------------------------------------------------------------------------------+ |
| | 🕐 24 Nov 2026, 14:15                                                         | |
| | Q: What was the reported grounding accuracy over 200 claims?                  | |
| | A: Irany et al. reported a 100.0% claim-level grounding accuracy...           | |
| | Source: https://arxiv.org/html/2602.00123                                     | |
| +-------------------------------------------------------------------------------+ |
|                                                                                   |
| ▶ Session: SciFact Corpus Evaluation (15 Interactions)                            |
+-----------------------------------------------------------------------------------+
```

---

### 2.6 View 5: 👤 User Profile & Settings (`page == "profile"`)
Account configuration, password updating, and deletion safeguarding.

```
+-----------------------------------------------------------------------------------+
| User Profile & Account Settings                                                   |
+-----------------------------------------------------------------------------------+
|                                                                                   |
| +-------------------------------------------------------------------------------+ |
| | User Information                                                              | |
| | Username: aashutosh                                                           | |
| | Email:    aashutosh@example.com                                               | |
| | Full Name: Aashutosh                                                          | |
| | Member Since: 24 August 2026                                                  | |
| +-------------------------------------------------------------------------------+ |
|                                                                                   |
| Update Password:                                                                  |
| [ Current password                                                            ]   |
| [ New password (min 8 chars)                                                  ]   |
| [ Confirm new password                                                        ]   |
| [ Update password → ]                                                             |
|                                                                                   |
| --------------------------------------------------------------------------------- |
| Danger Zone:                                                                      |
| Deleting your account will permanently purge all uploaded sessions and chat logs. |
| [ Confirm Password to Delete ]                                                    |
| [ 🗑 Delete Account Permanently ]                                                 |
| (Protected: 'admin' account cannot be deleted)                                    |
+-----------------------------------------------------------------------------------+
```
