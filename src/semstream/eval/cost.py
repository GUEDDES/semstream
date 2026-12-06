"""Runtime, peak VRAM, and 1 Hz GPU power/energy measurement utilities (E07)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class CostSummary:
    elapsed_seconds: float
    energy_joules: float
    energy_wh: float
    mean_power_w: float
    peak_power_w: float
    peak_vram_gb: float
    power_samples: int
    gpu_name: Optional[str] = None


class GpuPowerSampler:
    """Context manager sampling NVIDIA GPU power (W) and VRAM at ~1 Hz via pynvml."""

    def __init__(self, device_index: int = 0, interval_s: float = 1.0) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples_w: list[tuple[float, float]] = []
        self._peak_vram_bytes: int = 0
        self._gpu_name: Optional[str] = None
        self._t0: float = 0.0
        self._t1: float = 0.0
        self._nvml: Any = None
        self._handle: Any = None

    def _init_nvml(self) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            raw_name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = (
                raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            )
            return True
        except Exception:
            self._nvml = None
            self._handle = None
            return False

    def _sample_once(self) -> None:
        if self._nvml is None or self._handle is None:
            return
        try:
            mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._samples_w.append((time.perf_counter(), float(mw) / 1000.0))
            if int(mem.used) > self._peak_vram_bytes:
                self._peak_vram_bytes = int(mem.used)
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuPowerSampler":
        self._samples_w = []
        self._peak_vram_bytes = 0
        self._stop.clear()
        self._t0 = time.perf_counter()
        if self._init_nvml():
            self._sample_once()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        self._t1 = time.perf_counter()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None

    def summary(self) -> CostSummary:
        elapsed = max(0.0, self._t1 - self._t0)
        if not self._samples_w:
            return CostSummary(
                elapsed_seconds=round(elapsed, 3),
                energy_joules=0.0,
                energy_wh=0.0,
                mean_power_w=0.0,
                peak_power_w=0.0,
                peak_vram_gb=round(self._peak_vram_bytes / 1e9, 3),
                power_samples=0,
                gpu_name=self._gpu_name,
            )
        joules = integrate_power_joules(self._samples_w, total_elapsed_s=elapsed)
        watts = [w for _, w in self._samples_w]
        return CostSummary(
            elapsed_seconds=round(elapsed, 3),
            energy_joules=round(joules, 3),
            energy_wh=round(joules / 3600.0, 6),
            mean_power_w=round(sum(watts) / len(watts), 3),
            peak_power_w=round(max(watts), 3),
            peak_vram_gb=round(self._peak_vram_bytes / 1e9, 3),
            power_samples=len(watts),
            gpu_name=self._gpu_name,
        )


def integrate_power_joules(
    samples: Sequence[tuple[float, float]],
    *,
    total_elapsed_s: Optional[float] = None,
) -> float:
    """Trapezoidal integration of `(timestamp_s, power_w)` samples into Joules."""
    if not samples:
        return 0.0
    if len(samples) == 1:
        dt = total_elapsed_s if total_elapsed_s is not None else 0.0
        return max(0.0, dt * samples[0][1])
    total = 0.0
    for (t0, w0), (t1, w1) in zip(samples, samples[1:]):
        dt = max(0.0, t1 - t0)
        total += 0.5 * (w0 + w1) * dt
    return total
