"""
src/ingest/url_ingest.py
Session-scoped URL ingestion pipeline.

Orchestrates: fetch -> chunk -> filter -> embed -> atomic DB insert.
Each stage is independently testable (see scratch/test_*.py).
"""
import logging
import os
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

from src.chunk.splitter import Chunk
from src.embed.embedder import sparse_to_jsonable

load_dotenv()

logger = logging.getLogger("rag.ingest")

# Shared embedding constants — single source of truth for both
# embedder.py and this module so tuning one file updates both.
EMBED_BATCH_SIZE = 8
EMBED_MAX_LENGTH = 512

# Headings that produce bibliography/navigation noise with no answerable content.
# Applied post-chunk, pre-embed so they never enter the vector index.
# Consistent with base-corpus scoping precedent (release notes / about pages excluded).
_SKIP_HEADING_PREFIXES = (
    "References",
    "Bibliography",
    "Acknowledgment",
    "Acknowledgement",
    "Funding",
    "Conflict of Interest",
    "Declarations",
)


def filter_utility_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """
    Drop chunks whose heading matches known low-utility section prefixes.
    Appendix sections are intentionally kept — they contain ablation studies,
    methodology details, and eval scripts that are answerable content.
    """
    return [
        c for c in chunks
        if not any(c.heading.strip().startswith(p) for p in _SKIP_HEADING_PREFIXES)
    ]


def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))


class _AlreadyIngestedError(Exception):
    """Raised when all chunks for a URL already exist in the target session."""


class _InsertFailedUnexpectedlyError(Exception):
    """Raised when DB insert fails unexpectedly (e.g. sequence desync / unexpected conflict) despite pre-check passing."""


def insert_session_chunks(
    conn,
    chunks: list[Chunk],
    dense_vecs,        # numpy array shape (N, 1024)
    sparse_vecs,       # list of N dicts {token_id: weight} from model.encode()
    session_id: str,   # UUID string, caller-generated (not DB default)
    source_url: str,
    page_title: str,
    raw_content: str,
    user_id: int | None = None,
) -> int:
    """
    Atomically insert one document + all session chunks (with pre-computed
    embeddings) into Postgres in a single transaction.

    Returns the number of chunk rows inserted.
    Raises on any DB error — caller should handle and roll back if needed.

    Design (Option B): embeddings are computed in memory BEFORE any DB write,
    so a failed embed never leaves orphaned NULL-vector rows in chunks.
    """
    with conn.cursor() as cur:
        # Pre-check: check if URL was already ingested into this session
        cur.execute(
            "SELECT 1 FROM chunks WHERE session_id = %s AND source_url = %s LIMIT 1",
            (session_id, source_url),
        )
        if cur.fetchone() is not None:
            raise _AlreadyIngestedError(
                f"This URL has already been ingested into this session. "
                f"Delete it first if you want to re-ingest."
            )

        # 1. Insert document row — source_url used as filepath (unique per URL)
        cur.execute(
            """
            INSERT INTO documents (filepath, doc_title, category, raw_content)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (filepath) DO UPDATE
                SET doc_title   = EXCLUDED.doc_title,
                    raw_content = EXCLUDED.raw_content
            RETURNING id;
            """,
            (source_url, page_title, "session_upload", raw_content),
        )
        doc_id = cur.fetchone()[0]

        # 2. Insert all chunks with embeddings in one batch
        # ON CONFLICT DO NOTHING: if this exact (session_id, source_url, chunk_index)
        # combo already exists, skip silently rather than crashing.
        inserted_count = 0
        for chunk, dense, sparse in zip(chunks, dense_vecs, sparse_vecs):
            dense_list  = dense.tolist()
            sparse_json = sparse_to_jsonable(sparse)
            cur.execute(
                """
                INSERT INTO chunks (
                    document_id,
                    session_id,
                    user_id,
                    source_url,
                    page_title,
                    heading,
                    chunk_text,
                    parent_text,
                    chunk_index,
                    filepath,
                    category,
                    doc_title,
                    token_count,
                    dense_vector,
                    sparse_vector
                ) VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s,
                    %s::vector, %s::jsonb
                )
                ON CONFLICT DO NOTHING;
                """,
                (
                    doc_id,
                    session_id,
                    user_id,
                    source_url,
                    page_title,
                    chunk.heading,
                    chunk.chunk_text,
                    chunk.parent_text,
                    chunk.chunk_index,
                    source_url,       # filepath mirrors source_url for session chunks
                    "session_upload",
                    page_title,
                    chunk.token_count,
                    dense_list,
                    psycopg2.extras.Json(sparse_json),
                ),
            )
            inserted_count += cur.rowcount  # rowcount == 0 when ON CONFLICT skipped

    conn.commit()

    if inserted_count == 0:
        logger.error(
            f"[INGEST][ERROR] Insert failed unexpectedly: session_id={session_id}, "
            f"source_url={source_url}, inserted_count=0 despite pre-check passing. "
            f"Possible primary-key sequence desync or constraint conflict."
        )
        raise _InsertFailedUnexpectedlyError(
            f"Failed to insert chunks into the database due to an unexpected conflict or sequence desync "
            f"(session_id={session_id}, source_url={source_url})."
        )

    return inserted_count


def ingest_url(
    url: str,
    session_id: str,
    user_id: int | None = None,
    conn=None,
) -> dict:
    """
    Full pipeline for one URL: fetch -> chunk -> filter -> embed -> DB insert.

    Args:
        url:        The URL to ingest (arXiv abs/pdf URLs are normalized to /html/).
        session_id: Caller-generated UUID string for this Streamlit session.
        user_id:    Optional user ID for multi-user session scoping.
        conn:       Optional existing psycopg2 connection. If None, a new one is
                    opened and closed within this call (standalone use).

    Returns a result dict:
        {
            "url":        str,           # resolved/normalized URL
            "title":      str,
            "n_chunks":   int,           # number of chunks written to DB
            "status":     "ok" | "error",
            "error":      str | None,
            "error_type": "transient" | "permanent" | None,
        }

    On any failure the DB transaction is rolled back so no partial data is written.
    """
    from src.ingest.fetch import fetch_and_clean, FetchError, EmptyContentError
    from src.chunk.splitter import chunk_document
    from src.retrieve.hybrid_retriever import get_model

    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    result = {
        "url": url, "title": None, "n_chunks": 0,
        "status": "error", "error": None, "error_type": None,
    }

    try:
        # Stage 1: Fetch & clean
        fetched = fetch_and_clean(url)
        result["url"]   = fetched["url"]   # update to normalized URL
        result["title"] = fetched["title"]

        # Stage 2: Chunk + filter
        chunks_raw = chunk_document(
            fetched["markdown"],
            filepath=fetched["url"],
            category="session_upload",
            doc_title=fetched["title"],
        )
        chunks = filter_utility_chunks(chunks_raw)

        if not chunks:
            raise EmptyContentError(f"All chunks were filtered out for URL: {fetched['url']}")

        # Stage 3: Embed (uses module-level constants for consistency with embedder.py)
        model = get_model()
        output = model.encode(
            [c.chunk_text for c in chunks],
            batch_size=EMBED_BATCH_SIZE,
            max_length=EMBED_MAX_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        # Stage 4: Atomic DB insert
        n = insert_session_chunks(
            conn,
            chunks=chunks,
            dense_vecs=output["dense_vecs"],
            sparse_vecs=output["lexical_weights"],
            session_id=session_id,
            source_url=fetched["url"],
            page_title=fetched["title"],
            raw_content=fetched["markdown"],
            user_id=user_id,
        )

        result["n_chunks"] = n
        result["status"]   = "ok"

    except FetchError as e:
        conn.rollback()
        result["error"]      = str(e)
        result["error_type"] = "transient"

    except EmptyContentError as e:
        conn.rollback()
        result["error"]      = str(e)
        result["error_type"] = "permanent"

    except _AlreadyIngestedError as e:
        # No rollback needed — nothing was written
        result["error"]      = str(e)
        result["error_type"] = "already_exists"

    except _InsertFailedUnexpectedlyError as e:
        conn.rollback()
        result["error"]      = str(e)
        result["error_type"] = "insert_failed_unexpectedly"

    except Exception as e:
        conn.rollback()
        result["error"]      = f"{type(e).__name__}: {e}"
        result["error_type"] = "transient"  # assume DB/network; unknown errors treated as transient

    finally:
        if own_conn:
            conn.close()

    return result


def ingest_urls(
    urls: list[str],
    session_id: str,
    user_id: int | None = None,
) -> dict:
    """
    Batch orchestrator: calls ingest_url() for each URL, isolating per-URL failures.

    A failure on one URL does not abort the rest of the batch.
    Each URL gets its own DB connection so a rolled-back transaction on one
    does not affect others.

    Returns:
        {
            "ingested": [result_dict, ...],   # status == "ok"
            "failed":   [result_dict, ...],   # status == "error"
        }
    """
    ingested, failed = [], []
    for url in urls:
        result = ingest_url(url, session_id=session_id, user_id=user_id)
        if result["status"] == "ok":
            ingested.append(result)
        else:
            failed.append(result)
    return {"ingested": ingested, "failed": failed}

