import base64
import json
import threading
import time
import urllib.request

import pytest

from megaqwen.server import JobCancelled, QueueFull, RequestQueue, serve_in_thread


def test_queue_is_serial_and_fifo():
    events = []
    lock = threading.Lock()
    running = {"now": 0, "max": 0}

    def runner(job):
        with lock:
            running["now"] += 1
            running["max"] = max(running["max"], running["now"])
            events.append(("start", job.prompt))
        time.sleep(0.03)
        with lock:
            running["now"] -= 1
            events.append(("end", job.prompt))
        return job.prompt.upper()

    q = RequestQueue(runner, maxsize=4)
    try:
        a = q.submit("a")
        b = q.submit("b")
        assert a.wait(2) == "A"
        assert b.wait(2) == "B"
        assert running["max"] == 1
        assert [e[1] for e in events if e[0] == "end"] == ["a", "b"]
    finally:
        q.close()


def test_queue_full_rejects():
    gate = threading.Event()

    def runner(job):
        gate.wait(2)
        return None

    q = RequestQueue(runner, maxsize=1)
    try:
        q.submit("a")
        with pytest.raises(QueueFull):
            q.submit("b")
    finally:
        gate.set()
        q.close()


def test_cancel_queued_and_running():
    started = threading.Event()

    def runner(job):
        started.set()
        while True:
            job.progress("denoise", 1, 10)
            time.sleep(0.005)

    q = RequestQueue(runner, maxsize=4)
    try:
        running = q.submit("running")
        assert started.wait(1)
        queued = q.submit("queued")
        assert q.cancel(queued.id)
        with pytest.raises(JobCancelled):
            queued.wait(1)

        assert q.cancel(running.id)
        with pytest.raises(JobCancelled):
            running.wait(1)
    finally:
        q.close()


def test_http_submit_and_poll():
    def runner(job):
        job.progress("denoise", 1, 1)
        return b"\x89PNG fake"

    q = RequestQueue(runner, maxsize=2)
    server, _ = serve_in_thread(q, port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        req = urllib.request.Request(
            base + "/v1/generate",
            data=json.dumps({"prompt": "hello", "steps": 1}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            assert resp.status == 202
            job_id = json.load(resp)["id"]

        payload = None
        for _ in range(100):
            with urllib.request.urlopen(base + f"/v1/jobs/{job_id}", timeout=2) as resp:
                payload = json.load(resp)
            if payload["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.01)

        assert payload["state"] == "succeeded"
        assert base64.b64decode(payload["image_b64"]) == b"\x89PNG fake"

        with urllib.request.urlopen(base + "/health", timeout=2) as resp:
            health = json.load(resp)
        assert health["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        q.close()
