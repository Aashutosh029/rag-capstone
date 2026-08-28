"""
src/ingest/fetch.py
Fetches web pages and extracts clean markdown text using Trafilatura,
with URL normalization for arXiv HTML papers.
"""
import re
import trafilatura

_HTML_TAG_RE = re.compile(r"<[^>]+>")


class ExtractionError(Exception):
    """Base class for all fetch/extraction failures."""
    pass


class FetchError(ExtractionError):
    """Network-level failure (DNS, timeout, 404, connection refused).
    Transient — may be worth retrying or prompting the user to check the URL."""
    pass


class EmptyContentError(ExtractionError):
    """fetch_url() succeeded but trafilatura extracted no usable text.
    Permanent — JS-only page, paywall, or genuinely content-free.
    Retrying will not help."""
    pass


def normalize_url(url: str) -> str:
    """
    Normalizes specific URL patterns.
    E.g. maps arXiv abstract or PDF URLs to the official arXiv HTML format:
    - https://arxiv.org/abs/2312.12345 -> https://arxiv.org/html/2312.12345
    - https://arxiv.org/pdf/2312.12345 -> https://arxiv.org/html/2312.12345
    """
    url = url.strip()
    arxiv_match = re.search(r"arxiv\.org/(abs|pdf)/([0-9]+\.[0-9]+(?:v[0-9]+)?)", url)
    if arxiv_match:
        arxiv_id = arxiv_match.group(2)
        return f"https://arxiv.org/html/{arxiv_id}"
    return url


def fetch_and_clean(url: str) -> dict:
    """
    Fetches a web page and extracts clean markdown content and title.
    Returns: {"markdown": str, "title": str, "url": str}
    Raises: ExtractionError if fetching fails or content is empty.
    """
    target_url = normalize_url(url)
    downloaded = trafilatura.fetch_url(target_url)

    if not downloaded:
        raise FetchError(f"Failed to fetch content from URL: {target_url}")

    metadata = trafilatura.extract_metadata(downloaded)
    title = metadata.title if metadata and metadata.title else target_url

    clean_md = trafilatura.extract(
        downloaded,
        output_format="markdown",
        include_links=False,
        include_images=False,
        favor_recall=True,
    )

    if not clean_md or not clean_md.strip():
        raise EmptyContentError(f"Page has no extractable text (JS-only, paywall, or empty): {target_url}")

    # Strip any residual HTML tags that trafilatura leaves inside code blocks
    # (e.g. <font> / <span> used for ANSI-color terminal output in docs sites).
    # This does not affect markdown structure — only inline tag artifacts.
    clean_md = _HTML_TAG_RE.sub("", clean_md)

    return {
        "markdown": clean_md.strip(),
        "title": title.strip(),
        "url": target_url,
    }
