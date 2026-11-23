"""
src/ingest/fetch.py
Fetches web pages and extracts clean markdown text using Trafilatura,
with URL normalization for arXiv HTML papers.
"""
import re
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura

_HTML_TAG_RE = re.compile(r"<[^>]+>")

# RFC 6052 §2.1 — NAT64 well-known prefix. Python's ipaddress marks these
# IPv6 addresses as is_reserved even though they embed public IPv4 addresses.
# We unwrap the embedded IPv4 and apply the same set of checks to it.
_NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")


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


def _validate_public_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise FetchError(f"Invalid URL: {exc}") from exc

    if parsed.scheme.lower() != "https":
        raise FetchError("Only HTTPS URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise FetchError("URLs containing credentials are not allowed.")
    if not parsed.hostname:
        raise FetchError("URL must include a hostname.")
    if parsed.port not in (None, 443):
        raise FetchError("Only the standard HTTPS port is allowed.")

    try:
        addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError(f"Could not resolve hostname: {parsed.hostname}") from exc

    for address in addresses:
        raw_ip = ipaddress.ip_address(address[4][0].split("%", 1)[0])

        # Unwrap IPv4-mapped IPv6 (::ffff:x.x.x.x) so checks hit the real IPv4.
        if isinstance(raw_ip, ipaddress.IPv6Address) and raw_ip.ipv4_mapped is not None:
            check_ip: ipaddress.IPv4Address | ipaddress.IPv6Address = raw_ip.ipv4_mapped
        # Unwrap NAT64 (64:ff9b::/96) — Python marks these as is_reserved even
        # though the last 32 bits are a public IPv4.  Extract the embedded IPv4.
        elif isinstance(raw_ip, ipaddress.IPv6Address) and raw_ip in _NAT64_PREFIX:
            check_ip = ipaddress.ip_address(raw_ip.packed[-4:])
        else:
            check_ip = raw_ip

        if (
            check_ip.is_private
            or check_ip.is_loopback
            or check_ip.is_link_local
            or check_ip.is_multicast
            or check_ip.is_unspecified
            or check_ip.is_reserved
        ):
            raise FetchError("Private, local, or reserved network addresses are not allowed.")

    return url


def _fetch_https(url: str) -> str:
    current = _validate_public_url(url)
    for _ in range(5):
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            response = client.get(current)
        if response.is_redirect:
            location = response.headers.get("location")
            if not location:
                break
            current = _validate_public_url(urljoin(current, location))
            continue
        response.raise_for_status()
        return response.text
    raise FetchError("Too many redirects or redirect target is invalid.")


def fetch_and_clean(url: str) -> dict:
    """
    Fetches a web page and extracts clean markdown content and title.
    Returns: {"markdown": str, "title": str, "url": str}
    Raises: ExtractionError if fetching fails or content is empty.
    """
    target_url = normalize_url(url)
    downloaded = _fetch_https(target_url)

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
