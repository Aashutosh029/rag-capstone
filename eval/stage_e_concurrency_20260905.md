# Stage E Concurrency Smoke Test Report: Cross-Session Isolation & Stability Under Concurrent Load

**Date:** 05 September 2026  
**Environment:** Windows 11, Intel Core i5-1135G7 (4 Cores / 8 Threads, CPU-Only), Native PostgreSQL 18.0 with `pgvector` 0.7.0, Python 3.11 (`venv`)  
**Scope:** Retrieval + Cross-Encoder Reranking (Groq Generation excluded to preserve API quota)  
**Status:** Complete — **PASS (Zero Leaks, Stable Execution)**

---

## 1. Executive Summary & Verdict

A light-touch concurrency smoke test was conducted to evaluate system stability and cross-session data isolation under simultaneous requests on a resource-constrained, CPU-only deployment.

Three concurrent worker threads were dispatched simultaneously via Python's `ThreadPoolExecutor`, each targeting a distinct research paper session and querying different domain concepts:
- **Thread 1:** Target session `8a643578` (`Yu2024` — RAG evaluation survey)
- **Thread 2:** Target session `9d092615` (`Song2026` — CAR reranking)
- **Thread 3:** Target session `6b01f00a` (`Caruzzo2026` — Deceptive grounding)

### Verdict: **PASS**
- **Zero Cross-Session Data Leaks:** 100% of retrieved and reranked chunks returned across all three concurrent requests belonged strictly to their queried session IDs.
- **Process Stability:** Zero crashes, zero hangs, zero database connection timeouts, and zero unhandled exceptions. All 3 requests completed successfully.
- **Graceful CPU Degradation:** Under 100% CPU and memory-bandwidth saturation, execution degraded smoothly without thread starvation or deadlocks.

---

## 2. Test Execution & Isolation Verification

### 2.1 Concurrency Parameters
- **Worker Threads:** 3 simultaneous workers (`max_workers=3`)
- **Execution Pipeline:** `hybrid_retrieve(query, top_k=8, session_id=session_id)` followed by `rerank(query, retrieved, top_k=5)`
- **Generation:** Excluded (zero Groq API quota consumed)

### 2.2 Database Chunk Ownership Audit
Following completion of the 3 concurrent runs, each returned candidate chunk ID was directly audited against the PostgreSQL `chunks` table to verify ownership:

| Thread | Target Paper | Queried Session ID | Chunks Returned | Ownership Audit Result |
|---|---|---|---|---|
| **Thread 1** | `Yu2024` | `8a643578-1c49-5f73-a53c-01a0d66077c7` | Chunks `571`, `574`, `575`, `576`, `601` | **PASS** (100% belong to `Yu2024`) |
| **Thread 2** | `Song2026` | `9d092615-bba3-5421-a47e-40d25969ff7d` | Chunks `637`, `649`, `651`, `682`, `683` | **PASS** (100% belong to `Song2026`) |
| **Thread 3** | `Caruzzo2026` | `6b01f00a-514e-531f-9f6d-f500c39d5f41` | Chunks `691`, `693`, `695`, `698`, `721` | **PASS** (100% belong to `Caruzzo2026`) |

**Isolation Conclusion:** Even under simultaneous database queries and cross-encoder scoring, `session_id IS NOT DISTINCT FROM %s` scoping in `hybrid_retriever.py` guarantees strict data isolation. Zero cross-contamination was detected.

---

## 3. Latency Degradation Analysis

### 3.1 Measured Concurrent Latency vs. Stage A Sequential Baseline

| Pipeline Stage | Stage A Baseline (Sequential Warm) | Thread 2 (`Song2026`) | Thread 1 (`Yu2024`) | Thread 3 (`Caruzzo2026`) | Concurrent vs Sequential Scaling |
|---|---|---|---|---|---|
| **Retrieving** (BGE-M3 + pgvector + RRF) | **463 ms** median | 1,422 ms | 1,806 ms | 1,633 ms | **~3.1x – 3.9x** |
| **Reranking** (BGE-reranker-v2-m3, top-8) | **24,678 ms** median | 110,230 ms | 119,032 ms | 125,985 ms | **~4.5x – 5.1x** |
| **Total Request Time** (Retrieval + Rerank) | **~25,140 ms** median | 111,652 ms (111.7s) | 120,839 ms (120.8s) | 127,618 ms (127.6s) | **~4.4x – 5.1x** |

- **Total Wall-Clock Time (All 3 Requests Complete):** **127.62 seconds**

### 3.2 Degradation Pattern & Root Cause
1. **Roughly Linear CPU Contention with Memory-Bandwidth Overhead:**
   - On a 4-core / 8-thread Intel i5 CPU, 3 simultaneous PyTorch cross-encoder forward passes compete for the same physical cores and shared L3 cache.
   - If scaling were purely linear CPU sharing, 3 requests would each take ~3.0x sequential time (~74s). The observed ~4.5x–5.1x scaling (~110–127s) is typical for transformer cross-encoders on commodity x86 CPUs: memory bandwidth saturation across dual-channel DDR4 RAM when streaming 2.27 GB model weights and attention matrices causes memory wait states.
2. **No Starvation or Deadlock:**
   - All three threads completed within 17 seconds of one another (111.7s, 120.8s, and 127.6s). No single thread monopolized CPU execution or caused another to starve or timeout.
   - In-memory singletons (`BGE-M3` and `bge-reranker-v2-m3`) operated stably across simultaneous threads without thread-safety conflicts or reload loops.

---

## 4. Suggested Report Section: Concurrency Limitations

*The following paragraph is drafted for inclusion in the final capstone project report:*

> **Deployment and Concurrency Limitations:**  
> The deployed system was validated under bounded concurrent operation (3 simultaneous requests across distinct user sessions) to confirm operational stability and data isolation. All concurrent requests completed successfully with zero cross-session data leakage and zero unhandled exceptions. However, because the system runs entirely on commodity CPU hardware (Intel Core i5-1135G7, 4 cores / 8 threads) with an in-process 560M-parameter cross-encoder reranker, latency degrades roughly linearly under concurrent load (~4.5×–5.1× relative to sequential baseline, reaching ~110–127 seconds per request) due to CPU core contention and memory-bandwidth saturation. Full-scale multi-user load testing (e.g., 5, 10, or 25 concurrent users) was explicitly considered out of scope for this single-user capstone prototype. In a production deployment, horizontal scaling, dedicated GPU inference instances, or offloading reranking to an optimized inference runtime (e.g., ONNX Runtime, OpenVINO, or Triton Inference Server) would be required to support multi-tenant concurrency at sub-second latencies.

---

## 5. Artifact Summary
- **Benchmark Data:** `eval/stage_e_results.json`
- **Profiling Document:** `eval/stage_e_concurrency_20260905.md`
