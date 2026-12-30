"""Performance numbers for the live page's panel.

``SystemMonitor`` samples CPU, memory and GPU on its own thread (once a
second by default), so measuring never runs on the analysis path; the server
only reads its latest snapshot. ``PipelineStats`` collects per-frame timings
that the worker measures anyway (a few ``perf_counter`` calls per frame).
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import threading
import time
from collections import deque

log = logging.getLogger(__name__)

MB = 1024 * 1024


class Stat:
    """Last value, running average (EMA) and maximum of one measurement."""

    __slots__ = ("last", "avg", "max", "_a")

    def __init__(self, smoothing: float = 0.1) -> None:
        self.last: float | None = None
        self.avg: float | None = None
        self.max: float | None = None
        self._a = smoothing

    def add(self, v: float | None) -> None:
        if v is None:
            return
        self.last = v
        self.avg = v if self.avg is None else self._a * v + (1 - self._a) * self.avg
        self.max = v if self.max is None else max(self.max, v)

    def to_dict(self, digits: int = 1) -> dict:
        r = lambda v: None if v is None else round(v, digits)  # noqa: E731
        return {"last": r(self.last), "avg": r(self.avg), "max": r(self.max)}


def _torch():
    try:
        import torch

        return torch
    except ImportError:  # pragma: no cover
        return None


def machine_info() -> dict:
    """What this computer is: OS, CPU, cores, RAM, GPU and library versions."""
    import psutil

    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=2).stdout.strip() or cpu
        except Exception:  # noqa: BLE001
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), cpu)
        except OSError:
            pass
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu,
        "cores": f"{psutil.cpu_count(logical=False) or '?'} physical / {psutil.cpu_count()} logical",
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpu": "none",
        "python": platform.python_version(),
    }
    torch = _torch()
    if torch is not None:
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = f"{p.name} ({p.total_memory / 1024**3:.1f} GB)"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            info["gpu"] = "Apple GPU (Metal / mps, shares system memory)"
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


class SystemMonitor(threading.Thread):
    """Samples process and system load on a background thread; ``snapshot()`` is cheap."""

    def __init__(self, interval_s: float = 1.0) -> None:
        super().__init__(name="system-monitor", daemon=True)
        import psutil

        self._psutil = psutil
        self.interval_s = interval_s
        self._proc = psutil.Process(os.getpid())
        self._proc.cpu_percent(None)  # first call primes the counter
        psutil.cpu_percent(None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.ncpu = psutil.cpu_count() or 1
        self.stats = {k: Stat() for k in ("cpu_process", "cpu_system", "mem_process_mb", "mem_system_pct",
                                          "gpu_mem_mb", "gpu_cache_mb", "gpu_util")}
        self._snap: dict = {}
        self.machine = machine_info()
        torch = _torch()
        self._cuda = torch is not None and torch.cuda.is_available()
        self._mps = (not self._cuda and torch is not None and getattr(torch.backends, "mps", None) is not None
                     and torch.backends.mps.is_available())
        self._torch = torch

    def run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sample()
            except Exception as e:  # noqa: BLE001 - monitoring must never take the server down
                log.debug("monitor sample failed: %r", e)

    def stop(self) -> None:
        self._stop.set()

    def _gpu(self) -> tuple[float | None, float | None, float | None]:
        """(allocated MB, cached/reserved MB, utilisation %) or Nones."""
        t = self._torch
        if self._cuda:
            util = None
            try:
                util = float(t.cuda.utilization())  # needs pynvml / nvidia-ml-py
            except Exception:  # noqa: BLE001
                pass
            return t.cuda.memory_allocated() / MB, t.cuda.memory_reserved() / MB, util
        if self._mps:
            try:
                # Apple does not expose GPU utilisation without sudo (powermetrics): memory only.
                return t.mps.current_allocated_memory() / MB, t.mps.driver_allocated_memory() / MB, None
            except Exception:  # noqa: BLE001
                return None, None, None
        return None, None, None

    def _sample(self) -> None:
        ps = self._psutil
        cpu_proc = self._proc.cpu_percent(None) / self.ncpu  # % of the whole machine
        cpu_sys = ps.cpu_percent(None)
        rss = self._proc.memory_info().rss / MB
        vm = ps.virtual_memory()
        gpu_mem, gpu_cache, gpu_util = self._gpu()
        with self._lock:
            for k, v in (("cpu_process", cpu_proc), ("cpu_system", cpu_sys), ("mem_process_mb", rss),
                         ("mem_system_pct", vm.percent), ("gpu_mem_mb", gpu_mem), ("gpu_cache_mb", gpu_cache),
                         ("gpu_util", gpu_util)):
                self.stats[k].add(v)
            self._snap = {
                "t": time.time(),
                **{k: s.to_dict() for k, s in self.stats.items()},
                "mem_system_used_gb": round(vm.used / 1024**3, 1),
                "threads": self._proc.num_threads(),
                "gpu_kind": "cuda" if self._cuda else "mps" if self._mps else "none",
            }

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._snap)


class PipelineStats:
    """Per-connection timings, throughput and latency of the analysis worker."""

    def __init__(self) -> None:
        self.stages = {k: Stat() for k in ("decode_ms", "detect_ms", "camera_ms", "teams_ms", "ball_ms",
                                           "events_ms", "tactics_ms", "context_ms", "serialize_ms", "total_ms")}
        self.latency_ms = Stat()
        self.throughput = Stat()
        self._done: deque[float] = deque()
        self.processed = 0

    def frame_done(self, timings: dict, latency_ms: float) -> None:
        for k, v in timings.items():
            if k in self.stages:
                self.stages[k].add(v)
        self.latency_ms.add(latency_ms)
        now = time.monotonic()
        self._done.append(now)
        while self._done and now - self._done[0] > 2.0:
            self._done.popleft()
        self.processed += 1
        if len(self._done) > 1:
            self.throughput.add((len(self._done) - 1) / max(now - self._done[0], 1e-3))

    def to_dict(self) -> dict:
        return {"stages": {k: s.to_dict(2) for k, s in self.stages.items()},
                "latency_ms": self.latency_ms.to_dict(), "throughput_fps": self.throughput.to_dict()}
