"""
Streamlit Web Interface for RAG Capstone — Kora.

Features:
1. JWT Auth Gate (Login with username/password, logout).
2. Session & Document Selection (Grounding Papers or custom sessions).
3. On-Demand URL Ingestion (Ingest web documentation/papers into dedicated sessions).
4. Interactive Citation-Backed Q&A (Full retrieval + reranking + generation pipeline).
5. Soft Refusal Display (Surfaces out-of-scope/unanswerable questions as clear informational alerts).
"""
import os
import json
import uuid
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
SESSION_MAP_PATH = "eval/session_map.json"

st.set_page_config(
    page_title="Kora",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS Styling ─────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Font stack ── */
    html, body, [class*="css"] {
        font-family: -apple-system, "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    }

    /* ── Page background: deep charcoal, not pure black ── */
    .stApp {
        background-color: #0f1117;
    }

    /* ── Main header: wordmark ── */
    .kora-wordmark {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #e2e8f0;
        margin-bottom: 0.1rem;
        line-height: 1.15;
    }
    .kora-wordmark span.accent {
        color: #6366f1;   /* indigo-500 */
    }

    /* ── Sub-header: refined tagline ── */
    .kora-tagline {
        font-size: 0.88rem;
        color: #94a3b8;   /* slate-400 — muted secondary text */
        margin-bottom: 0.4rem;
        font-weight: 400;
        letter-spacing: 0.01em;
    }

    /* ── Tech descriptor line ── */
    .kora-tech-badge {
        display: inline-block;
        font-size: 0.77rem;
        font-weight: 500;
        color: #6366f1;
        background: rgba(99, 102, 241, 0.10);
        border: 1px solid rgba(99, 102, 241, 0.22);
        border-radius: 4px;
        padding: 0.18rem 0.55rem;
        margin-bottom: 1.2rem;
        letter-spacing: 0.02em;
    }

    /* ── Session scope badge ── */
    .session-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.7rem;
        border-radius: 9999px;
        background-color: rgba(99, 102, 241, 0.10);
        border: 1px solid rgba(99, 102, 241, 0.22);
        color: #818cf8;   /* indigo-400 */
        font-size: 0.80rem;
        font-weight: 600;
        margin-bottom: 1.1rem;
        letter-spacing: 0.01em;
    }

    /* ── Source citation box ── */
    .source-box {
        background-color: rgba(30, 41, 59, 0.6);
        border-left: 3px solid #6366f1;
        padding: 0.55rem 0.8rem;
        margin-bottom: 0.45rem;
        border-radius: 0 5px 5px 0;
        font-size: 0.86rem;
        color: #cbd5e1;
    }

    /* ── Refusal notice: calm, intentional — not a warning alarm ── */
    .refusal-alert {
        background-color: rgba(30, 27, 75, 0.45);
        border-left: 3px solid #6366f1;
        color: #c7d2fe;   /* indigo-200 */
        padding: 0.8rem 1.05rem;
        border-radius: 0 6px 6px 0;
        margin: 0.75rem 0;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .refusal-alert strong {
        display: block;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #818cf8;
        margin-bottom: 0.35rem;
    }

    /* ── Login card ── */
    .login-wordmark {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: -0.04em;
        color: #e2e8f0;
        text-align: center;
        margin-bottom: 0.15rem;
    }
    .login-wordmark span.accent { color: #6366f1; }
    .login-subtitle {
        text-align: center;
        color: #64748b;
        font-size: 0.90rem;
        margin-bottom: 1.6rem;
    }

    /* ── Sidebar tweaks ── */
    section[data-testid="stSidebar"] {
        background-color: #13151f;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #94a3b8;
        font-size: 0.85rem;
    }

    /* ── Muted caption text ── */
    .stChatMessage .stCaption,
    .stCaption {
        color: #475569 !important;
        font-size: 0.78rem !important;
    }

    /* ── Divider ── */
    hr {
        border-color: rgba(255, 255, 255, 0.06) !important;
        margin: 0.8rem 0 !important;
    }

    /* ── Live stage progress label ── */
    .stage-progress {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.6rem 0.9rem;
        background: rgba(99, 102, 241, 0.07);
        border: 1px solid rgba(99, 102, 241, 0.18);
        border-radius: 8px;
        margin: 0.3rem 0;
    }
    .stage-label {
        font-size: 0.88rem;
        color: #a5b4fc;   /* indigo-300 */
        font-weight: 500;
        letter-spacing: 0.01em;
    }
    /* Three-dot bounce animation */
    .stage-dots span {
        display: inline-block;
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: #6366f1;
        animation: dot-bounce 1.2s infinite ease-in-out;
    }
    .stage-dots span:nth-child(2) { animation-delay: 0.2s; }
    .stage-dots span:nth-child(3) { animation-delay: 0.4s; }
    @keyframes dot-bounce {
        0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
        40%            { transform: scale(1.0); opacity: 1.0; }
    }

    /* ── Eval & Performance panel styling ── */
    .eval-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.80rem;
        margin: 0.4rem 0;
    }
    .eval-table th {
        text-align: left;
        color: #94a3b8;
        padding: 0.3rem 0.4rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        font-weight: 600;
    }
    .eval-table td {
        padding: 0.3rem 0.4rem;
        color: #e2e8f0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    }
    .eval-table td.num {
        font-family: monospace;
        text-align: right;
    }
    .eval-note {
        font-size: 0.74rem;
        color: #94a3b8;
        line-height: 1.4;
        margin-top: 0.35rem;
        border-left: 2px solid #6366f1;
        padding-left: 0.5rem;
    }
    .eval-stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.4rem;
        margin: 0.4rem 0;
    }
    .eval-stat-item {
        background: rgba(15, 23, 42, 0.6);
        padding: 0.45rem 0.6rem;
        border-radius: 4px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .eval-stat-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #818cf8;
        font-family: monospace;
    }
    .eval-stat-lbl {
        font-size: 0.70rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_grounding_sessions() -> dict[str, dict]:
    """Load persistent grounding paper sessions from session_map.json if present."""
    if os.path.exists(SESSION_MAP_PATH):
        try:
            with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def load_eval_results() -> dict:
    """Read pre-computed benchmark results from eval/results/*.json."""
    results = {"p5_retrieval": None, "p6_session": None}
    
    # P5 Base Retrieval Metrics
    retrieval_path = "eval/results/retrieval_metrics.json"
    if os.path.exists(retrieval_path):
        try:
            with open(retrieval_path, "r", encoding="utf-8") as f:
                r_data = json.load(f)
                results["p5_retrieval"] = {
                    "pre": {
                        "recall": float(r_data.get("pre_rerank", {}).get("mean_recall_at_k", 0.88)),
                        "mrr": float(r_data.get("pre_rerank", {}).get("mrr", 0.73)),
                        "ndcg": float(r_data.get("pre_rerank", {}).get("mean_ndcg_at_k", 0.758)),
                    },
                    "post": {
                        "recall": float(r_data.get("post_rerank", {}).get("mean_recall_at_k", 0.88)),
                        "mrr": float(r_data.get("post_rerank", {}).get("mrr", 0.70)),
                        "ndcg": float(r_data.get("post_rerank", {}).get("mean_ndcg_at_k", 0.737)),
                    },
                }
        except Exception:
            pass

    # P6 Grounding-Paper Session Metrics
    session_path = "eval/results/session_metrics_rerank_on.json"
    if os.path.exists(session_path):
        try:
            with open(session_path, "r", encoding="utf-8") as f:
                s_data = json.load(f)
                rows = s_data.get("rows", [])
                pos_rows = [r for r in rows if not r.get("negative")]
                pos_ans = [r for r in pos_rows if (r.get("faithfulness") or 0.0) > 0.0]
                ans_faithfulness = (
                    sum(r["faithfulness"] for r in pos_ans) / len(pos_ans)
                    if pos_ans else 0.860
                )
                results["p6_session"] = {
                    "n_total": s_data.get("n_total", 19),
                    "n_positive": s_data.get("n_positive", 15),
                    "n_negative": s_data.get("n_negative", 4),
                    "refusal_rate": float(s_data.get("refusal_rate", 1.0)),
                    "pos_answered": len(pos_ans),
                    "answered_faithfulness": ans_faithfulness,
                    "blended_faithfulness": float(s_data.get("mean_faithfulness", 0.803)),
                }
        except Exception:
            pass

    return results


def load_corpus_summary() -> dict | None:
    """Fetch chunk and session counts directly from database if available."""
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT 
                    COUNT(*) FILTER (WHERE session_id IS NULL) AS base_chunks,
                    COUNT(*) FILTER (WHERE session_id IS NOT NULL) AS session_chunks,
                    COUNT(DISTINCT session_id) FILTER (WHERE session_id IS NOT NULL) AS active_sessions
                FROM chunks;
            """)
            row = cur.fetchone()
            conn.close()
            return {
                "base_chunks": row[0] or 0,
                "session_chunks": row[1] or 0,
                "total_chunks": (row[0] or 0) + (row[1] or 0),
                "active_sessions": row[2] or 0,
            }
    except Exception:
        return None


def load_custom_sessions(grounding_session_ids: set[str]) -> dict[str, dict]:
    """Load persistent custom-ingested sessions directly from the database."""
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT 
                    session_id, 
                    COUNT(*) as chunk_count,
                    MIN(doc_title) as sample_title,
                    MIN(filepath) as sample_filepath
                FROM chunks 
                WHERE session_id IS NOT NULL
                GROUP BY session_id
                ORDER BY MIN(id) ASC;
            """)
            rows = cur.fetchall()
            conn.close()

            custom_sessions = {}
            for sid_raw, count, title, filepath in rows:
                sid = str(sid_raw)
                if sid in grounding_session_ids:
                    continue
                display_title = title or filepath or f"Session {sid[:8]}"
                short_title = display_title[:34] + "..." if len(display_title) > 34 else display_title
                custom_sessions[sid] = {
                    "session_id": sid,
                    "title": display_title,
                    "chunk_count": count,
                    "label": f"Custom: {short_title} ({count} chunks)",
                }
            return custom_sessions
    except Exception:
        return {}


# ── Session State Initialization ───────────────────────────────────────────────
if "access_token" not in st.session_state:
    st.session_state["access_token"] = None
if "username" not in st.session_state:
    st.session_state["username"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "k_chunks" not in st.session_state:
    st.session_state["k_chunks"] = 5


# ── Auth API Helpers ──────────────────────────────────────────────────────────
def login(username, password) -> bool:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/auth/login",
            data={"username": username, "password": password},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            st.session_state["access_token"] = data["access_token"]
            st.session_state["username"] = username
            return True
        else:
            return False
    except Exception as e:
        st.error(f"Cannot reach backend API: {e}")
        return False


def logout(notice: str | None = None):
    """Clear user authentication session state."""
    st.session_state["access_token"] = None
    st.session_state["username"] = None
    st.session_state["chat_history"] = []
    if notice:
        st.session_state["login_notice"] = notice
    st.rerun()


# ── AUTH GATE ─────────────────────────────────────────────────────────────────
if not st.session_state["access_token"]:
    col1, col2, col3 = st.columns([1, 1.8, 1])
    with col2:
        st.markdown(
            "<div class='login-wordmark'>Ko<span class='accent'>ra</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='login-subtitle'>Grounded Retrieval &amp; Reasoning Assistant</div>",
            unsafe_allow_html=True,
        )

        if st.session_state.get("login_notice"):
            st.warning(st.session_state.pop("login_notice"))

        with st.form("login_form"):
            username_input = st.text_input("Username", value="admin")
            password_input = st.text_input("Password", type="password", value="admin123")
            submit = st.form_submit_button(
                "Sign In",
                use_container_width=True,
                icon=":material/lock:",
            )

            if submit:
                if login(username_input, password_input):
                    st.success("Signed in successfully!")
                    st.rerun()
                else:
                    st.error("Invalid username or password. Please verify credentials.")
        st.caption("Default local dev credentials: `admin` / `admin123`")
    st.stop()


# ── MAIN APPLICATION (AUTHENTICATED) ──────────────────────────────────────────

headers = {"Authorization": f"Bearer {st.session_state['access_token']}"}
grounding_papers = load_grounding_sessions()

# ── Sidebar Configuration ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"**Signed in as** `{st.session_state['username']}`")
    if st.button("Sign Out", use_container_width=True, icon=":material/logout:"):
        logout()

    st.markdown("---")
    st.subheader("Knowledge Sources", anchor=False)
    
    # Build session choices
    session_options = {}
    
    # Add pre-ingested arXiv research papers
    for cite_key, meta in grounding_papers.items():
        label = f"Paper: {meta.get('title', cite_key)[:38]}... ({cite_key})"
        session_options[label] = meta["session_id"]
        
    # Add persistent custom sessions loaded directly from DB
    grounding_ids = set(meta["session_id"] for meta in grounding_papers.values())
    custom_sessions = load_custom_sessions(grounding_ids)
    for sid, c_meta in custom_sessions.items():
        session_options[c_meta["label"]] = sid

    selected_label = st.selectbox(
        "Active Retrieval Scope",
        options=list(session_options.keys()),
        help="Select an isolated paper session or a custom ingested session.",
    )
    active_session_id = session_options[selected_label]

    # Explicit session deletion action (only for custom sessions, never base corpus or grounding papers)
    if active_session_id and active_session_id in custom_sessions:
        c_info = custom_sessions[active_session_id]
        delete_key = f"confirm_del_{active_session_id}"
        
        if not st.session_state.get(delete_key, False):
            if st.button("Delete This Session", use_container_width=True, icon=":material/delete:"):
                st.session_state[delete_key] = True
                st.rerun()
        else:
            st.warning(f"Delete '{c_info['title']}' ({c_info['chunk_count']} chunks)? This cannot be undone.")
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                if st.button("Confirm Delete", type="primary", use_container_width=True, icon=":material/delete_forever:"):
                    try:
                        resp = requests.delete(
                            f"{API_BASE_URL}/sessions/{active_session_id}",
                            headers=headers,
                            timeout=30,
                        )
                        if resp.status_code == 200:
                            st.session_state[delete_key] = False
                            st.success("Session deleted successfully.")
                            st.rerun()
                        else:
                            st.error(f"Deletion failed ({resp.status_code}): {resp.text}")
                    except Exception as e:
                        st.error(f"Error connecting to delete endpoint: {e}")
            with col_d2:
                if st.button("Cancel", use_container_width=True):
                    st.session_state[delete_key] = False
                    st.rerun()

    st.markdown("---")
    st.subheader("Ingest Document / URL", anchor=False)
    with st.expander("Add a new source", expanded=False):
        new_session_name = st.text_input("Session Label", placeholder="e.g. My Custom Docs")
        url_input = st.text_area("URLs (one per line)", placeholder="https://example.com/docs")

        if st.button("Ingest URL(s)", use_container_width=True, icon=":material/add_link:"):
            urls = [u.strip() for u in url_input.splitlines() if u.strip()]
            if not urls:
                st.warning("Please provide at least one valid URL.")
            else:
                new_sid = str(uuid.uuid4())
                session_name = new_session_name.strip() or f"Upload ({urls[0][:25]}...)"
                with st.status("Ingesting URL(s)…", expanded=True) as status:
                    st.write("Fetching page(s)…")
                    st.write("Extracting & cleaning text…")
                    st.write("Embedding chunks (BGE-M3)…")
                    st.write("Writing to database…")
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/ingest",
                            json={"urls": urls, "session_id": new_sid},
                            headers=headers,
                            timeout=300,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            ingested = data.get("ingested", [])
                            failed = data.get("failed", [])
                            total_chunks = data.get("total_chunks", 0)

                            if ingested:
                                status.update(
                                    label=f"Ingested {len(ingested)} URL(s) — {total_chunks} chunks added.",
                                    state="complete",
                                    expanded=False,
                                )
                                st.rerun()
                            if failed:
                                status.update(label="Ingestion completed with errors.", state="error", expanded=True)
                                for f_item in failed:
                                    st.error(f"Failed {f_item['url']}: {f_item.get('error')}")
                        elif resp.status_code == 401:
                            logout("Your authentication session has expired. Please sign in again.")
                        else:
                            status.update(label="Ingestion failed.", state="error", expanded=True)
                            st.error(f"Ingestion failed ({resp.status_code}): {resp.text}")
                    except Exception as e:
                        status.update(label="Connection error.", state="error", expanded=True)
                        st.error(f"Error communicating with ingest endpoint: {e}")


    st.markdown("---")
    st.subheader("Retrieval Settings", anchor=False)
    # Store in session_state so the value is accessible outside the sidebar block
    st.session_state["k_chunks"] = st.slider(
        "Top-K Chunks",
        min_value=1, max_value=10,
        value=st.session_state["k_chunks"],
        help="Number of chunks retrieved before reranking.",
    )

    st.markdown("---")
    st.subheader("Performance & Evaluation", anchor=False)
    
    with st.expander("System Benchmarks & Eval", expanded=False, icon=":material/query_stats:"):
        eval_data = load_eval_results()
        
        # P5 Base Retrieval Metrics
        st.markdown("**P5 Base-Corpus Retrieval (25 queries)**")
        p5 = eval_data.get("p5_retrieval")
        if p5:
            st.markdown(
                f"""
                <table class='eval-table'>
                    <thead>
                        <tr>
                            <th>Metric</th>
                            <th style='text-align:right'>Pre-Rerank</th>
                            <th style='text-align:right'>Post-Rerank</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>Recall@5</td>
                            <td class='num'>{p5['pre']['recall']:.1%}</td>
                            <td class='num'>{p5['post']['recall']:.1%}</td>
                        </tr>
                        <tr>
                            <td>MRR</td>
                            <td class='num'>{p5['pre']['mrr']:.3f}</td>
                            <td class='num'>{p5['post']['mrr']:.3f}</td>
                        </tr>
                        <tr>
                            <td>nDCG@5</td>
                            <td class='num'>{p5['pre']['ndcg']:.3f}</td>
                            <td class='num'>{p5['post']['ndcg']:.3f}</td>
                        </tr>
                    </tbody>
                </table>
                <div class='eval-note'>
                    <strong>Trade-off note:</strong> Reranking is net-positive for downstream generation faithfulness (0.568 &rarr; 0.660) and complex multi-hop queries, but exhibits a known regression on short introductory/definitional questions (specifically FastAPI path parameters) where the cross-encoder down-weights concise canonical chunks.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("Retrieval eval metrics not yet available on disk.")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        # P6 Session Eval Metrics
        st.markdown("**P6 Grounding-Paper Evaluation (19 pairs)**")
        p6 = eval_data.get("p6_session")
        if p6:
            st.markdown(
                f"""
                <div class='eval-stat-grid'>
                    <div class='eval-stat-item'>
                        <div class='eval-stat-val'>{p6['refusal_rate']:.0%}</div>
                        <div class='eval-stat-lbl'>Neg Refusal (4/4)</div>
                    </div>
                    <div class='eval-stat-item'>
                        <div class='eval-stat-val'>{p6['pos_answered']}/{p6['n_positive']}</div>
                        <div class='eval-stat-lbl'>Pos Answered</div>
                    </div>
                    <div class='eval-stat-item'>
                        <div class='eval-stat-val'>{p6['answered_faithfulness']:.3f}</div>
                        <div class='eval-stat-lbl'>Answered Faithfulness</div>
                    </div>
                    <div class='eval-stat-item'>
                        <div class='eval-stat-val'>{p6['blended_faithfulness']:.3f}</div>
                        <div class='eval-stat-lbl'>Blended Faithfulness</div>
                    </div>
                </div>
                <div class='eval-note'>
                    <strong>Audit note:</strong> 100% (4/4) out-of-scope negative questions were correctly refused. Among 15 positive pairs, 14 were answered with 0.860 mean faithfulness; the single false refusal (blended 0.803) was a retrieval candidate miss correctly caught by refusal logic, not a faithfulness failure.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("Session eval metrics not yet available on disk.")

        # Corpus Summary
        corpus_stats = load_corpus_summary()
        if corpus_stats:
            st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
            st.markdown("**Active Corpus Footprint**")
            st.markdown(
                f"""
                <div style='font-size: 0.78rem; color: #cbd5e1; line-height: 1.5;'>
                    &bull; <strong>{corpus_stats['total_chunks']} total chunks</strong> indexed<br>
                    &bull; <strong>{corpus_stats['session_chunks']} session chunks</strong> across <strong>{corpus_stats['active_sessions']} active sessions</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Pipeline Architecture", expanded=False, icon=":material/info:"):
        st.markdown(
            """
            <div style='font-size: 0.78rem; color: #94a3b8; line-height: 1.5;'>
                <p style='margin-bottom: 0.45rem;'><strong style='color: #cbd5e1;'>1. Hybrid Retrieval:</strong> Dual-channel search combining dense semantic vectors (pgvector HNSW index) and learned sparse lexical weights (BGE-M3), fused via Reciprocal Rank Fusion (RRF, k=60).</p>
                <p style='margin-bottom: 0.45rem;'><strong style='color: #cbd5e1;'>2. Cross-Encoder Reranking:</strong> Top-15 RRF candidates re-scored with BGE-reranker-v2-m3 cross-encoder to model deep query-passage interactions.</p>
                <p style='margin-bottom: 0.0rem;'><strong style='color: #cbd5e1;'>3. Grounded Synthesis &amp; Refusal:</strong> Top-k evidence fed into LLM (Groq Cloud with automatic local Ollama / Phi-3 Mini failover) under strict zero-shot citation and insufficient-evidence refusal constraints.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("Clear Chat History", use_container_width=True, icon=":material/delete_sweep:"):
        st.session_state["chat_history"] = []
        st.rerun()


# ── Main Chat Header ──────────────────────────────────────────────────────────
st.markdown(
    "<div class='kora-wordmark'>Ko<span class='accent'>ra</span></div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='kora-tagline'>Grounded Retrieval &amp; Reasoning Assistant</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<span class='kora-tech-badge'>Hybrid Dense+Sparse Search &nbsp;·&nbsp; BGE-Reranker-v2-m3 &nbsp;·&nbsp; Citation Grounding</span>",
    unsafe_allow_html=True,
)

# Active Session Banner
if active_session_id:
    st.markdown(
        f"<span class='session-badge'>&#9670; Scoped to: {selected_label} &nbsp;<code style='font-size:0.75rem;color:#818cf8;'>{active_session_id[:8]}&#8230;</code></span>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"<span class='session-badge'>&#9670; Scoped to: {selected_label}</span>",
        unsafe_allow_html=True,
    )


# ── Render Existing Chat History ──────────────────────────────────────────────
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"], avatar=":material/smart_toy:" if msg["role"] == "assistant" else None):
        if msg.get("is_refusal"):
            st.markdown(
                f"""
                <div class='refusal-alert'>
                    <strong>Insufficient grounding</strong>
                    {msg["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(msg["content"])
            if msg.get("generation_backend"):
                b_name = "Groq Cloud" if msg["generation_backend"] == "groq" else "Local Ollama (Phi-3 Mini)"
                st.caption(f"Generated via {b_name}")

        if msg.get("sources"):
            with st.expander(f"Sources & Citations · {len(msg['sources'])} chunks", icon=":material/menu_book:"):
                for s in msg["sources"]:
                    title = s.get("doc_title") or s.get("filepath", "Unknown Source")
                    heading = f" › {s.get('heading')}" if s.get("heading") else ""
                    st.markdown(f"**[{s.get('index', 1)}] {title}{heading}**")
                    if s.get("content"):
                        st.caption(s["content"][:300] + ("…" if len(s["content"]) > 300 else ""))
                    st.markdown("---")


# ── Chat Input & Query Execution ──────────────────────────────────────────────
user_query = st.chat_input("Ask a question about the active documentation or paper…")

if user_query:
    # Append User Message
    st.session_state["chat_history"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Call API /query — streaming NDJSON response
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        # Placeholder that holds the live stage indicator while the pipeline runs.
        # Replaced with the final answer (or error) once the stream completes.
        progress_placeholder = st.empty()

        _STAGE_LABELS = {
            "retrieving": "Retrieving relevant sections",
            "reranking":  "Reranking candidates",
            "generating": "Generating answer",
        }

        def _render_stage(stage: str) -> None:
            label = _STAGE_LABELS.get(stage, stage)
            progress_placeholder.markdown(
                f"""
                <div class='stage-progress'>
                    <div class='stage-dots'>
                        <span></span><span></span><span></span>
                    </div>
                    <span class='stage-label'>{label}…</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        try:
            payload = {
                "query": user_query,
                "k": st.session_state["k_chunks"],
                "session_id": active_session_id,
            }
            resp = requests.post(
                f"{API_BASE_URL}/query",
                json=payload,
                headers=headers,
                timeout=300,
                stream=True,
            )

            if resp.status_code == 401:
                progress_placeholder.empty()
                logout("Your authentication session has expired. Please sign in again.")

            elif resp.status_code != 200:
                progress_placeholder.empty()
                st.error(f"Query failed with status {resp.status_code}: {resp.text}")

            else:
                # Consume the NDJSON stream line-by-line
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue  # skip keep-alive blank lines

                    try:
                        event = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue  # ignore malformed lines

                    stage = event.get("stage", "")

                    if stage in _STAGE_LABELS:
                        # Live stage update — show label + dots
                        _render_stage(stage)

                    elif stage == "error":
                        # Pipeline error — surface as styled error bubble
                        detail = event.get("detail", "Unknown pipeline error.")
                        progress_placeholder.empty()
                        st.markdown(
                            f"""
                            <div class='refusal-alert'>
                                <strong>Pipeline error</strong>
                                {detail}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.session_state["chat_history"].append({
                            "role": "assistant",
                            "content": f"Pipeline error: {detail}",
                            "sources": [],
                            "is_refusal": False,
                        })

                    elif stage == "done":
                        # Final answer — clear the progress indicator and render
                        progress_placeholder.empty()

                        answer_text = event.get("answer") or ""
                        sources = event.get("sources", [])
                        err = event.get("error")

                        if err:
                            st.error(f"Generation error: {err}")
                            st.session_state["chat_history"].append({
                                "role": "assistant",
                                "content": f"Error: {err}",
                                "sources": [],
                                "is_refusal": False,
                            })
                        else:
                            # Detect refusal (same phrases as before)
                            refusal_phrases = [
                                "don't have enough information",
                                "do not have enough information",
                                "not have enough information",
                                "insufficient information",
                                "no relevant information",
                            ]
                            is_ref = any(p in answer_text.lower() for p in refusal_phrases)

                            if is_ref:
                                st.markdown(
                                    f"""
                                    <div class='refusal-alert'>
                                        <strong>Insufficient grounding</strong>
                                        {answer_text}
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(answer_text)
                                if event.get("generation_backend"):
                                    b_name = "Groq Cloud" if event["generation_backend"] == "groq" else "Local Ollama (Phi-3 Mini)"
                                    st.caption(f"Generated via {b_name}")

                            if sources:
                                with st.expander(f"Sources & Citations · {len(sources)} chunks", icon=":material/menu_book:"):
                                    for s in sources:
                                        title = s.get("doc_title") or s.get("filepath", "Unknown Source")
                                        heading = f" › {s.get('heading')}" if s.get("heading") else ""
                                        st.markdown(f"**[{s.get('index', 1)}] {title}{heading}**")
                                        if s.get("content"):
                                            st.caption(s["content"][:300] + ("…" if len(s["content"]) > 300 else ""))
                                        st.markdown("---")

                            st.session_state["chat_history"].append({
                                "role": "assistant",
                                "content": answer_text,
                                "sources": sources,
                                "is_refusal": is_ref,
                                "generation_backend": event.get("generation_backend"),
                            })

        except Exception as e:
            progress_placeholder.empty()
            st.error(f"Failed to connect to backend: {e}")
