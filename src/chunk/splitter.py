import re
import tiktoken
from dataclasses import dataclass, field

# Use a fast, good-enough tokenizer for sizing (not tied to any paid API)
_encoder = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


@dataclass
class Chunk:
    heading: str
    chunk_text: str
    parent_text: str
    chunk_index: int
    filepath: str = ""
    category: str = ""
    doc_title: str = ""
    token_count: int = field(init=False)

    def __post_init__(self):
        self.token_count = count_tokens(self.chunk_text)


def split_on_headings(md_text: str) -> list[tuple[str, str]]:
    """
    Splits markdown into (heading, body) sections based on # / ## / ### boundaries.
    Content before the first heading gets heading="".
    """
    # Match lines starting with 1-3 #'s followed by a space
    heading_pattern = re.compile(r'^(#{1,3})\s+(.*)$', re.MULTILINE)
    matches = list(heading_pattern.finditer(md_text))

    if not matches:
        return [("", md_text.strip())] if md_text.strip() else []

    sections = []

    # Content before first heading (often just a title or nothing)
    if matches[0].start() > 0:
        preamble = md_text[:matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        body = md_text[start:end].strip()
        if body:
            sections.append((heading, body))

    return sections


def sliding_window(text: str, max_tokens: int = 300, overlap_tokens: int = 50) -> list[str]:
    """
    Splits oversized text into overlapping token windows.
    Overlap preserves context across window boundaries.
    """
    tokens = _encoder.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    windows = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        window_tokens = tokens[start:end]
        windows.append(_encoder.decode(window_tokens))
        if end == len(tokens):
            break
        start = end - overlap_tokens  # step back for overlap

    return windows


def chunk_document(md_text: str, filepath: str = "", category: str = "",
                    doc_title: str = "", max_tokens: int = 300) -> list[Chunk]:
    sections = split_on_headings(md_text)
    chunks = []
    idx = 0

    for heading, body in sections:
        token_count = count_tokens(body)

        if token_count <= max_tokens:
            chunks.append(Chunk(
                heading=heading,
                chunk_text=body,
                parent_text=body,
                chunk_index=idx,
                filepath=filepath,
                category=category,
                doc_title=doc_title,
            ))
            idx += 1
        else:
            # Oversized section: sliding-window fallback.
            # parent_text stays the FULL section — this is chunk-reference retrieval,
            # the small window is only what gets embedded.
            windows = sliding_window(body, max_tokens=max_tokens)
            for w in windows:
                chunks.append(Chunk(
                    heading=heading,
                    chunk_text=w,
                    parent_text=body,
                    chunk_index=idx,
                    filepath=filepath,
                    category=category,
                    doc_title=doc_title,
                ))
                idx += 1

    return chunks