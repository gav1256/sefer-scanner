"""Telling a network failure apart from a page that cannot be read.

Some readers fetch something from the web while a page is read: the
DictaRashi model (rashi.py) on first use, and Google Vision when its key is
set (google_ocr.py). When the web cannot be reached (offline, a firewall, a
proxy, or certificates the computer's SSL cannot check), the page is still
read with the local OCR and the layout says so in its "network" field; the
person is told about the connection, not asked to photograph the page again.
"""
from __future__ import annotations

import http.client
import socket
import ssl
import urllib.error


def is_network_error(e: BaseException) -> bool:
    """Did `e` (or what caused it) come from reaching a server?"""
    seen = 0
    while e is not None and seen < 5:
        if isinstance(e, (urllib.error.URLError, ssl.SSLError, socket.timeout, TimeoutError, ConnectionError,
                          socket.gaierror, http.client.HTTPException)):
            return True
        e = e.__cause__ or e.__context__
        seen += 1
    return False


def looks_like_network(why: str) -> bool:
    """The same, from an error already written down as text (older layouts)."""
    w = why or ""
    return any(k in w for k in ("URLError", "SSLError", "CERTIFICATE_VERIFY_FAILED", "TimeoutError",
                                "ConnectionError", "ConnectionRefused", "ConnectionReset", "gaierror",
                                "Name or service not known", "Temporary failure in name resolution",
                                "RemoteDisconnected", "timed out"))


def describe(e: BaseException) -> str:
    """A short reason, for the layout and the report."""
    r = getattr(e, "reason", None)
    text = f"{type(e).__name__}: {r if r is not None else e}"
    return " ".join(text.split())[:200]
