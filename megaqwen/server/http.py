"""Minimal local HTTP API for CLI / script clients.

This is a custom REST API, not ComfyUI's /prompt + /ws protocol. The
experimental HTTP-client node in comfyui-megaqwen/ talks to this API.
"""

from __future__ import annotations

import base64
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .queue import Job, QueueFull, RequestQueue


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # keep the CLI quiet

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1 << 20:
            raise ValueError("bad Content-Length")
        return json.loads(self.rfile.read(length))

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            _json_response(self, HTTPStatus.OK, {"ok": True, **self.server.queue.health()})
            return
        if path.startswith("/v1/jobs/"):
            job = self.server.queue.get(path.rsplit("/", 1)[-1])
            if job is None:
                _json_response(self, HTTPStatus.NOT_FOUND, {"error": "job not found"})
            else:
                _json_response(self, HTTPStatus.OK, self._job_payload(job))
            return
        _json_response(self, HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/v1/generate":
            try:
                body = self._read_json()
                prompt = body.pop("prompt")
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                job = self.server.queue.submit(prompt, **body)
            except QueueFull as exc:
                _json_response(self, HTTPStatus.TOO_MANY_REQUESTS, {"error": str(exc)})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                _json_response(self, HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                _json_response(self, HTTPStatus.ACCEPTED, {"id": job.id, **job.to_dict()})
            return
        if path.startswith("/v1/jobs/") and path.endswith("/cancel"):
            job_id = path.split("/")[-2]
            ok = self.server.queue.cancel(job_id)
            _json_response(self, HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"cancelled": ok})
            return
        _json_response(self, HTTPStatus.NOT_FOUND, {"error": "not found"})

    @staticmethod
    def _job_payload(job: Job) -> dict[str, Any]:
        payload = job.to_dict()
        if isinstance(job.result, (bytes, bytearray)):
            payload["image_b64"] = base64.b64encode(bytes(job.result)).decode()
        elif job.result is not None and job.state == "succeeded":
            payload["result"] = job.result
        return payload


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], queue: RequestQueue):
        super().__init__(addr, _Handler)
        self.queue = queue


def create_server(queue: RequestQueue, host: str = "127.0.0.1", port: int = 8189) -> ThreadingHTTPServer:
    return _Server((host, port), queue)


def serve(queue: RequestQueue, host: str = "127.0.0.1", port: int = 8189) -> None:
    server = create_server(queue, host, port)
    print(f"megaqwen listening on http://{host}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def serve_in_thread(queue: RequestQueue, host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = create_server(queue, host, port)
    thread = threading.Thread(target=server.serve_forever, name="megaqwen-http", daemon=True)
    thread.start()
    return server, thread
