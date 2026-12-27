"""Hardware resource monitoring and adaptive throttling via psutil."""

from __future__ import annotations

import os
import platform
import shutil
import time
from typing import Any

import psutil

from backend.app.core.config import DATA_DIR, settings


def get_system_snapshot() -> dict[str, Any]:
    """Return a real-time CPU, RAM, disk, and process resource snapshot."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    disk = shutil.disk_usage(str(DATA_DIR))
    cpu_pct = psutil.cpu_percent(interval=None)
    proc_mem_mb = proc.memory_info().rss / (1024 * 1024)
    proc_cpu_pct = proc.cpu_percent(interval=None)

    profile = settings.profile
    throttled = (
        cpu_pct >= profile.scheduler.cpu_throttle_percent
        or vm.percent >= profile.scheduler.ram_throttle_percent
    )

    warnings: list[str] = []
    if cpu_pct >= profile.scheduler.cpu_throttle_percent:
        warnings.append(f"High system CPU ({cpu_pct:.1f}% >= {profile.scheduler.cpu_throttle_percent:.0f}%) — reducing detection FPS.")
    if vm.percent >= profile.scheduler.ram_throttle_percent:
        warnings.append(f"High system RAM ({vm.percent:.1f}% >= {profile.scheduler.ram_throttle_percent:.0f}%) — limiting frame queues.")
    if disk.free < 2 * 1024**3:
        warnings.append(f"Low disk space ({disk.free / 1024**3:.2f} GB free).")

    return {
        "timestamp": time.time(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_count_logical": os.cpu_count() or 1,
        "cpu_count_physical": psutil.cpu_count(logical=False) or 1,
        "cpu_percent": round(cpu_pct, 1),
        "ram_total_gb": round(vm.total / 1024**3, 2),
        "ram_used_gb": round(vm.used / 1024**3, 2),
        "ram_available_gb": round(vm.available / 1024**3, 2),
        "ram_percent": round(vm.percent, 1),
        "disk_total_gb": round(disk.total / 1024**3, 2),
        "disk_free_gb": round(disk.free / 1024**3, 2),
        "disk_percent": round((disk.used / disk.total) * 100, 1) if disk.total else 0.0,
        "process_cpu_percent": round(proc_cpu_pct, 1),
        "process_ram_mb": round(proc_mem_mb, 1),
        "active_profile": settings.active_profile_name,
        "throttled": throttled,
        "warnings": warnings,
    }


def compute_adaptive_fps(base_fps: float, min_fps: float, cpu_pct: float | None = None, ram_pct: float | None = None) -> float:
    """Reduce target detection FPS smoothly when system CPU or RAM nears profile thresholds."""
    if cpu_pct is None or ram_pct is None:
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        ram_pct = vm.percent
    sched = settings.profile.scheduler
    pressure = max(
        cpu_pct / max(sched.cpu_throttle_percent, 1.0),
        ram_pct / max(sched.ram_throttle_percent, 1.0),
    )
    if pressure >= 1.15:
        return min_fps
    if pressure >= 0.90:
        # Linearly scale from base_fps down to min_fps
        factor = 1.0 - (pressure - 0.90) / 0.25
        return round(max(min_fps, min_fps + (base_fps - min_fps) * factor), 2)
    return base_fps
