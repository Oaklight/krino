"""Tunnel-pinned HTTPS transport for the Rosetta gateway (stdlib only).

ANL DNS rewrites ``oaklight.top`` to a honeypot address.  This transport therefore
never resolves the gateway name: it opens the TCP socket to the explicit tunnel
endpoint (default ``127.0.0.1:18443``) and runs TLS with SNI and full certificate
and hostname verification for the real gateway hostname.  There is no fallback; if
the tunnel endpoint is not loopback or is not configured, construction fails.
"""

from __future__ import annotations

import http.client
import socket
import ssl
import time
from typing import Mapping
from urllib.parse import urlsplit

from probing.scripts.jev_client import RawResponse

GATEWAY_HOST = "rosetta.service.oaklight.top"
DEFAULT_TUNNEL = ("127.0.0.1", 18443)


class TunnelConfigError(RuntimeError):
    pass


class _PinnedConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, tunnel: tuple[str, int], timeout: float, context: ssl.SSLContext) -> None:
        super().__init__(host, 443, timeout=timeout, context=context)
        self._tunnel_addr = tunnel
        self._ctx = context

    def connect(self) -> None:  # TCP to the tunnel, TLS for the real name
        raw = socket.create_connection(self._tunnel_addr, self.timeout)
        self.sock = self._ctx.wrap_socket(raw, server_hostname=self.host)


class TunnelTransport:
    def __init__(self, host: str = GATEWAY_HOST, tunnel: tuple[str, int] = DEFAULT_TUNNEL) -> None:
        if tunnel[0] not in ("127.0.0.1", "::1", "localhost"):
            raise TunnelConfigError(f"tunnel endpoint must be loopback, got {tunnel[0]!r}")
        self.host, self.tunnel = host, tunnel
        self.context = ssl.create_default_context()  # verify chain and hostname
        self.context.check_hostname = True
        self.context.verify_mode = ssl.CERT_REQUIRED

    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> RawResponse:
        parts = urlsplit(url)
        if parts.hostname != self.host:
            raise TunnelConfigError(f"refusing {parts.hostname!r}: transport is pinned to {self.host!r}")
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        conn = _PinnedConnection(self.host, self.tunnel, timeout, self.context)
        started = time.perf_counter()
        try:
            conn.request("POST", path, body=body, headers=dict(headers))
            resp = conn.getresponse()
            ttfb = time.perf_counter() - started
            data = resp.read()
            total = time.perf_counter() - started
            return RawResponse(resp.status, {k.lower(): v for k, v in resp.getheaders()}, data, ttfb, total)
        finally:
            conn.close()

    def get(self, path: str, headers: Mapping[str, str], timeout: float = 15.0) -> tuple[int, bytes]:
        conn = _PinnedConnection(self.host, self.tunnel, timeout, self.context)
        try:
            conn.request("GET", path, headers=dict(headers))
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()
