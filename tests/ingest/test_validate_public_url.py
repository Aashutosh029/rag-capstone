"""
tests/ingest/test_validate_public_url.py

Unit tests for _validate_public_url in src/ingest/fetch.py.
All tests mock socket.getaddrinfo so no network is required.
"""
import ipaddress
import socket
from unittest.mock import patch

import pytest

from src.ingest.fetch import FetchError, _validate_public_url


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _addr_entry(ip_str: str) -> tuple:
    """Build a fake getaddrinfo tuple for a given IP string."""
    return (socket.AF_INET6, socket.SOCK_STREAM, 0, "", (ip_str, 443, 0, 0))


def _make_addrinfo(*ip_strings):
    return [_addr_entry(ip) for ip in ip_strings]


GOOD_URL = "https://example.com/"


# ---------------------------------------------------------------------------
# Legacy / literal cases — must still be blocked
# ---------------------------------------------------------------------------

class TestLiteralBlocked:
    def test_http_scheme_blocked(self):
        """http:// URLs must be rejected regardless of IP."""
        with pytest.raises(FetchError, match="Only HTTPS"):
            _validate_public_url("http://example.com/")

    def test_loopback_ipv4_blocked(self):
        """127.0.0.1 must be blocked (loopback)."""
        with patch("socket.getaddrinfo", return_value=_make_addrinfo("127.0.0.1")):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_link_local_blocked(self):
        """169.254.169.254 (AWS metadata / link-local) must be blocked."""
        with patch("socket.getaddrinfo", return_value=_make_addrinfo("169.254.169.254")):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_private_rfc1918_blocked(self):
        """192.168.1.1 (RFC 1918) must be blocked."""
        with patch("socket.getaddrinfo", return_value=_make_addrinfo("192.168.1.1")):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_public_ipv4_allowed(self):
        """151.101.1.42 (Fastly / public) must be allowed."""
        with patch("socket.getaddrinfo", return_value=_make_addrinfo("151.101.1.42")):
            result = _validate_public_url(GOOD_URL)
        assert result == GOOD_URL


# ---------------------------------------------------------------------------
# IPv4-mapped IPv6  (::ffff:x.x.x.x)
# ---------------------------------------------------------------------------

class TestIPv4Mapped:
    def test_mapped_private_blocked(self):
        """::ffff:192.168.1.1 embeds a private IPv4 → must be blocked."""
        mapped_private = str(ipaddress.IPv6Address("::ffff:192.168.1.1"))
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(mapped_private)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_mapped_loopback_blocked(self):
        """::ffff:127.0.0.1 embeds loopback → must be blocked."""
        mapped_loopback = str(ipaddress.IPv6Address("::ffff:127.0.0.1"))
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(mapped_loopback)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_mapped_public_allowed(self):
        """::ffff:151.101.1.42 embeds a public IPv4 → must be allowed."""
        mapped_public = str(ipaddress.IPv6Address("::ffff:151.101.1.42"))
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(mapped_public)):
            result = _validate_public_url(GOOD_URL)
        assert result == GOOD_URL


# ---------------------------------------------------------------------------
# NAT64  (64:ff9b::/96)
# ---------------------------------------------------------------------------

class TestNAT64:
    def _nat64(self, ipv4_str: str) -> str:
        """Build a NAT64 address string for a given IPv4 literal."""
        v4 = ipaddress.IPv4Address(ipv4_str)
        packed = bytes(12) + v4.packed  # 96-bit zero prefix, NOT the real NAT64 prefix
        # Use the actual NAT64 prefix: 64:ff9b::/96
        prefix = ipaddress.ip_network("64:ff9b::/96")
        nat64_int = int(prefix.network_address) | int(v4)
        return str(ipaddress.IPv6Address(nat64_int))

    def test_nat64_embedded_private_blocked(self):
        """NAT64 address wrapping 192.168.1.1 must be blocked."""
        nat64_private = self._nat64("192.168.1.1")
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(nat64_private)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_nat64_embedded_loopback_blocked(self):
        """NAT64 address wrapping 127.0.0.1 must be blocked."""
        nat64_loopback = self._nat64("127.0.0.1")
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(nat64_loopback)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_nat64_embedded_public_allowed(self):
        """NAT64 address wrapping 151.101.195.42 (arxiv.org) must be allowed."""
        nat64_public = self._nat64("151.101.195.42")
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(nat64_public)):
            result = _validate_public_url(GOOD_URL)
        assert result == GOOD_URL

    def test_nat64_embedded_link_local_blocked(self):
        """NAT64 address wrapping 169.254.169.254 must be blocked."""
        nat64_ll = self._nat64("169.254.169.254")
        with patch("socket.getaddrinfo", return_value=_make_addrinfo(nat64_ll)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)

    def test_mixed_public_ipv4_and_nat64_private_blocked(self):
        """If ANY address is private the whole request must be blocked,
        even if other addresses are public (TOCTOU / DNS rebinding guard)."""
        nat64_private = self._nat64("10.0.0.1")
        public_ipv4 = "151.101.195.42"
        with patch("socket.getaddrinfo",
                   return_value=_make_addrinfo(public_ipv4, nat64_private)):
            with pytest.raises(FetchError, match="Private, local, or reserved"):
                _validate_public_url(GOOD_URL)
