from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    chunk_id: int
    doc_title: str
    heading: str | None
    filepath: str
    content: str
    score: float


# Explicit grounding + refusal instruction. This is the load-bearing defense
# against ungrounded generation your Wallat et al. and Deceptive Grounding
# papers flag as a real failure mode, not just prompt boilerplate.
SYSTEM_PROMPT = (
    "You are a technical research and documentation assistant answering questions using ONLY "
    "the provided context. Follow these rules strictly:\n"
    "1. Answer only using information present in the context below.\n"
    "2. If the context does not contain enough information to answer, say exactly: "
    "\"I don't have enough information in the provided documentation to answer this.\" "
    "Do not guess, do not use outside knowledge.\n"
    "3. When you use a fact from a specific source, reference it inline as [Source N].\n"
    "4. Be concise and technically precise. Prefer code examples from the context "
    "over paraphrased explanations when both are available."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        heading = f" > {c.heading}" if c.heading else ""
        header = f"[Source {i}] {c.doc_title}{heading} ({c.filepath})"
        blocks.append(f"{header}\n{c.content}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context = format_context(chunks)
    return f"Context:\n{context}\n\n---\n\nQuestion: {query}\n\nAnswer:"
