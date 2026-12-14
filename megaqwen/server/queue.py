"""Single-worker request queue.

Only one GPU worker runs at a time.  Requests are FIFO, bounded, cancellable, and
carry progress events for local HTTP / CLI clients.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable


class QueueFull(RuntimeError):
    pass


class JobCancelled(RuntimeError):
    pass


@dataclass
class Job:
    prompt: str
    params: dict[str, Any]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "queued"  # queued | running | succeeded | failed | cancelled
    stage: str = ""
    step: int = 0
    total_steps: int = 0
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Future = field(default_factory=Future)

    def progress(self, stage: str, step: int, total_steps: int) -> None:
        self.stage = stage
        self.step = int(step)
        self.total_steps = int(total_steps)
        if self.cancel_event.is_set():
            raise JobCancelled()

    def raise_if_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()

    def wait(self, timeout: float | None = None) -> Any:
        try:
            return self.future.result(timeout=timeout)
        except FutureTimeout:
            raise TimeoutError(f"job {self.id} did not finish in {timeout}s") from None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state,
            "stage": self.stage,
            "step": self.step,
            "total_steps": self.total_steps,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


Runner = Callable[[Job], Any]


class RequestQueue:
    """Bounded FIFO + exactly one worker thread."""

    def __init__(self, runner: Runner, maxsize: int = 8, name: str = "megaqwen-worker"):
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self._runner = runner
        self._queue: queue.Queue[Job | None] = queue.Queue(maxsize=maxsize)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._running: Job | None = None
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    @property
    def maxsize(self) -> int:
        return self._queue.maxsize

    def submit(self, prompt: str, **params: Any) -> Job:
        job = Job(prompt=prompt, params=params)
        with self._lock:
            self._jobs[job.id] = job
        try:
            self._queue.put_nowait(job)
        except queue.Full as exc:
            with self._lock:
                self._jobs.pop(job.id, None)
            raise QueueFull(f"queue is full ({self.maxsize})") from exc
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.state in ("succeeded", "failed", "cancelled"):
            return False
        job.cancel_event.set()
        if job.state == "queued":
            # The worker will skip it when it pops the queue.
            job.state = "cancelled"
            job.finished_at = time.time()
            job.future.set_exception(JobCancelled())
        return True

    def health(self) -> dict[str, Any]:
        with self._lock:
            running = self._running.id if self._running else None
            counts: dict[str, int] = {}
            for j in self._jobs.values():
                counts[j.state] = counts.get(j.state, 0) + 1
        return {
            "queued": self._queue.qsize(),
            "running": running,
            "jobs": counts,
            "maxsize": self.maxsize,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            if job.state == "cancelled":
                self._queue.task_done()
                continue
            with self._lock:
                self._running = job
            job.state = "running"
            job.started_at = time.time()
            job.raise_if_cancelled()
            try:
                result = self._runner(job)
                job.raise_if_cancelled()
                job.result = result
                job.state = "succeeded"
                job.future.set_result(result)
            except JobCancelled:
                job.state = "cancelled"
                job.future.set_exception(JobCancelled())
            except Exception as exc:  # keep the worker alive
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.future.set_exception(exc)
            finally:
                job.finished_at = time.time()
                with self._lock:
                    self._running = None
                self._queue.task_done()

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout)
