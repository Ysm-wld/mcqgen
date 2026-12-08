"""Local LLMs through llama.cpp's llama-server, one model resident at a time.

The development laptop has ~4.7 GB of free RAM (M0), so the generator (Qwen3.5-4B) and
the checker (Gemma 4 E2B) are never loaded together: `ModelManager.use()` stops the
running server before starting another. Each server is a child process on localhost
with an OpenAI-compatible API; this module talks to it with the standard library only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from .config import LLMSpec
from .settings import models_dir

log = logging.getLogger(__name__)


class ServingError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    finish_reason: str


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def verify_sha256(path: Path, expected: str | None) -> None:
    """Check a GGUF file once per process (hashing 3 GB takes a few seconds)."""
    if not expected or path in _VERIFIED:
        return
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ServingError(f"{path.name}: sha256 mismatch; re-download with benchmarks/m0/download.py")
    _VERIFIED.add(path)


_VERIFIED: set[Path] = set()


class LlamaServer:
    """One llama-server child process serving one model."""

    def __init__(self, spec: LLMSpec, server_bin: str, startup_timeout_s: float = 300):
        root = models_dir()
        self.spec = spec
        self.requested = spec  # what the caller asked for (differs from spec after a CPU fallback)
        self.exe = root / server_bin
        self.model = root / spec.gguf
        for p in (self.exe, self.model):
            if not p.exists():
                raise ServingError(f"missing {p}; run `uv run python benchmarks/m0/download.py`")
        verify_sha256(self.model, spec.sha256)
        self.port = _free_port()
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None
        self.log_path = root / f"llama-server-{self.model.stem}.log"

    def start(self) -> LlamaServer:
        cmd = [str(self.exe), "-m", str(self.model), "-c", str(self.spec.context),
               "-np", str(self.spec.parallel), "-b", str(self.spec.batch), "-ub", str(self.spec.batch),
               "--host", "127.0.0.1", "--port", str(self.port), "-ngl", str(self.spec.gpu_layers),
               "--reasoning", "off"]
        log.info("starting llama-server for %s on port %d", self.model.name, self.port)
        self._log = self.log_path.open("w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < self.startup_timeout_s:
            if self.proc.poll() is not None:
                raise ServingError(f"llama-server exited ({self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        log.info("%s ready in %.1f s", self.model.name, time.perf_counter() - t0)
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        self.stop()
        raise ServingError(f"llama-server for {self.model.name} not ready after {self.startup_timeout_s} s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if getattr(self, "_log", None):
            self._log.close()
            self._log = None

    def chat(self, messages: list[dict], *, schema: dict | None = None, max_tokens: int = 512,
             seed: int = 13, timeout_s: float = 600) -> ChatResult:
        body: dict = {"messages": messages, "temperature": 0, "seed": seed, "max_tokens": max_tokens,
                      "chat_template_kwargs": {"enable_thinking": False}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    resp = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                # A 5xx here was "bad allocation" in the M2 smoke run: a transient
                # out-of-memory on a RAM-starved machine. Retry once after a pause.
                if e.code >= 500 and attempt == 1:
                    log.warning("llama-server returned %d; retrying once", e.code)
                    time.sleep(2)
                    continue
                raise ServingError(f"llama-server request failed: {e}") from e
            except (urllib.error.URLError, OSError) as e:  # includes timeouts and resets
                raise ServingError(f"llama-server request failed: {e}") from e
        choice = resp["choices"][0]
        usage = resp.get("usage", {})
        return ChatResult(choice["message"].get("content") or "", usage.get("prompt_tokens", 0),
                          usage.get("completion_tokens", 0), time.perf_counter() - t0,
                          choice.get("finish_reason", ""))


class ModelManager:
    """Keeps at most one LlamaServer running; switching models stops the previous one."""

    def __init__(self, server_bin: str, cpu_server_bin: str | None = None):
        self.server_bin = server_bin
        self.cpu_server_bin = cpu_server_bin or server_bin
        self.current: LlamaServer | None = None
        self.swaps = 0
        self.cpu_fallbacks = 0

    def use(self, spec: LLMSpec) -> LlamaServer:
        if self.current and self.current.requested == spec:
            return self.current
        self.close()
        try:
            self.current = LlamaServer(spec, self.server_bin).start()
        except ServingError:
            if not spec.gpu_layers:
                raise
            # Vulkan needs pinned (non-pageable) host memory; on a RAM-starved machine the
            # allocation fails, while the CPU backend can still page. Slower, but it runs.
            log.warning("GPU offload failed for %s; retrying on CPU only", spec.gguf)
            # The Vulkan build allocates pinned buffers even with 0 GPU layers: use the CPU build.
            self.current = LlamaServer(spec.model_copy(update={"gpu_layers": 0}), self.cpu_server_bin).start()
            self.cpu_fallbacks += 1
        self.current.requested = spec
        self.swaps += 1
        return self.current

    def close(self) -> None:
        if self.current:
            self.current.stop()
            self.current = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
