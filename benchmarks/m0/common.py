"""Shared helpers for the M0 feasibility benchmarks: system info, memory sampling, results."""

from __future__ import annotations

import json
import platform
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Self

import psutil

import mcqgen  # noqa: F401  (sets HF_HOME)
from mcqgen.settings import models_dir

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "m0_feasibility"
MODELS = models_dir()

# Self-written passage (no third-party text) used as generation context, so benchmark
# outputs can be committed. Topic matches the course material the system targets.
PASSAGE = """\
A computer network connects devices so that they can share data and resources. End devices
such as laptops, printers and servers attach to the network through a network interface card,
which gives each device a unique hardware address called a MAC address.
A hub is the simplest connecting device. When a frame arrives on one port, the hub repeats it
out of every other port, so all attached devices share a single collision domain and must take
turns to transmit. Because of this, hubs waste bandwidth and are rarely used today.
A switch improves on the hub by learning which MAC address is reachable on which port. It
forwards a frame only to the port of the destination device, and every port forms its own
collision domain. All ports of a switch still belong to the same broadcast domain.
A router connects different networks and makes forwarding decisions using IP addresses rather
than MAC addresses. Each router interface is a separate broadcast domain, which is why routers
are used to divide large networks and to connect a local area network to the internet.
A local area network covers a small area such as a building, while a wide area network spans
cities or countries and is usually built by connecting many local networks with routers.
"""


def system_info() -> dict:
    vm = psutil.virtual_memory()
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_total_gb": round(vm.total / 2**30, 1),
        "ram_available_gb": round(vm.available / 2**30, 1),
        "python": platform.python_version(),
    }


class PeakMemory:
    """Sample the resident set (Windows: working set) of a process tree in a thread."""

    def __init__(self, pid: int | None = None, interval: float = 0.2):
        self.proc = psutil.Process(pid)
        self.interval = interval
        self.peak = 0
        self.min_available = psutil.virtual_memory().available
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _rss(self) -> int:
        try:
            procs = [self.proc, *self.proc.children(recursive=True)]
            return sum(p.memory_info().rss for p in procs if p.is_running())
        except psutil.Error:
            return 0

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            self.min_available = min(self.min_available, psutil.virtual_memory().available)
            time.sleep(self.interval)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_gb(self) -> float:
        return round(self.peak / 2**30, 2)

    @property
    def min_available_gb(self) -> float:
        return round(self.min_available / 2**30, 2)


def save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"system": system_info(), **payload}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"saved {path}")
    return path
