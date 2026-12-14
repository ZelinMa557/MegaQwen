"""Tiny stdlib-only client for the ``megaqwen serve`` REST API.

Deliberately has no ComfyUI / torch / requests imports so it can be tested
standalone.  The API is a custom REST protocol, *not* ComfyUI's /prompt + /ws.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

DEFAULT_SERVER_URL = "http://127.0.0.1:8189"

# The server always lives on localhost; never let HTTP_PROXY / ALL_PROXY from
# the user's shell hijack these requests (otherwise a dead port returns a
# confusing "HTTP 502 upstream connect failed" instead of connection refused).
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class MegaQwenClientError(RuntimeError):
    pass


def _request(method: str, url: str, payload: dict[str, Any] | None = None,
             timeout: float = 10.0) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:400]
        if exc.code == 429:
            raise MegaQwenClientError(
                "MegaQwen queue is full (429). Wait for the running job or raise "
                "--queue-size on `megaqwen serve`.") from None
        raise MegaQwenClientError(f"{method} {url} -> HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MegaQwenClientError(
            f"Cannot reach MegaQwen at {url} ({exc}). "
            "Start the server first: megaqwen serve --model-dir <converted-model> --port 8189") from None
    except (ValueError, json.JSONDecodeError) as exc:
        raise MegaQwenClientError(f"Bad JSON from {url}: {exc}") from None


class MegaQwenClient:
    def __init__(self, server_url: str = DEFAULT_SERVER_URL, timeout: float = 10.0):
        self.base = server_url.rstrip("/")
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return f"{self.base}{path}"

    def health(self) -> dict[str, Any]:
        return _request("GET", self._url("/health"), timeout=self.timeout)

    def submit(self, **params: Any) -> str:
        reply = _request("POST", self._url("/v1/generate"), params, timeout=self.timeout)
        job_id = reply.get("id")
        if not job_id:
            raise MegaQwenClientError(f"submit returned no job id: {reply}")
        return str(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        try:
            return _request("GET", self._url(f"/v1/jobs/{job_id}"), timeout=self.timeout)
        except MegaQwenClientError as exc:
            if "HTTP 404" in str(exc):
                raise MegaQwenClientError(f"job {job_id} not found on {self.base}") from None
            raise

    def cancel(self, job_id: str) -> bool:
        try:
            reply = _request("POST", self._url(f"/v1/jobs/{job_id}/cancel"), {}, timeout=self.timeout)
            return bool(reply.get("cancelled"))
        except MegaQwenClientError:
            return False
