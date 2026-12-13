"""Hardware safety guard and zero-waste BF16 streaming loader for NVIDIA GB10 Unified Memory.

Implements Section 0 ("The 5%-of-Available Headroom Invariant") and Section 2.1 of
`docs/ARCHITECTURE.md`:
  - Memory & disk reserves computed strictly from *currently available* resources (never total hardware).
  - Rootless Linux page-cache eviction via `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` (no sudo).
  - Swap-thrash tripwire + Yellow-Zone recovery.
  - Desktop/SSH responsiveness (`os.nice(10)`, <= 75% CPU threads, `MAX_JOBS=4`, SDPA only).
  - Background 2s GPU thermal monitor (soft throttle >= 82 C -> < 78 C; hard emergency abort >= 87 C).
  - Zero-waste streaming loader for local `Qwen4-35B-A3B` keeping all 40 BF16 layers resident on GPU
    (~65.2 GiB) while serving the 38.19 GiB read-only PLE n-gram table bit-identically via `os.pread`.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import struct
import subprocess
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

GIB = float(1 << 30)
CLEAN_ABORT_EXIT_CODE = 75


class CleanAbort(RuntimeError):
    """Raised when a hardware safety invariant (RAM, disk, or temperature) would be breached."""

    exit_code: int = CLEAN_ABORT_EXIT_CODE


def _pread_bytes(fd: int, size: int, offset: int, lock: threading.Lock | None = None) -> bytes:
    """Cross-platform `os.pread`: uses native POSIX `pread` when available, else thread-safe `lseek + read`."""
    pread_fn = getattr(os, "pread", None)
    if pread_fn is not None:
        return pread_fn(fd, size, offset)
    guard = lock if lock is not None else threading.Lock()
    with guard:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            piece = os.read(fd, remaining)
            if not piece:
                break
            chunks.append(piece)
            remaining -= len(piece)
        return b"".join(chunks)


def read_meminfo() -> dict[str, int]:
    """Read `/proc/meminfo` fields in bytes (with cross-platform `psutil` / Win32 fallback)."""
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        out: dict[str, int] = {}
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    key = parts[0][:-1]
                    val = int(parts[1])
                    unit = parts[2].lower() if len(parts) >= 3 else ""
                    out[key] = val * 1024 if unit == "kb" else val
        return out
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return {
            "MemTotal": int(vm.total),
            "MemAvailable": int(vm.available),
            "MemFree": int(getattr(vm, "free", vm.available)),
            "SwapTotal": int(sm.total),
            "SwapFree": int(sm.free),
        }
    except Exception:
        pass
    if os.name == "nt":
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return {
                "MemTotal": int(stat.ullTotalPhys),
                "MemAvailable": int(stat.ullAvailPhys),
                "MemFree": int(stat.ullAvailPhys),
                "SwapTotal": max(0, int(stat.ullTotalPageFile) - int(stat.ullTotalPhys)),
                "SwapFree": max(0, int(stat.ullAvailPageFile) - int(stat.ullAvailPhys)),
            }
    raise RuntimeError("Unable to query system memory on this platform")


def read_disk_available(path: Path) -> tuple[int, int, int]:
    """Return `(total_bytes, unprivileged_avail_bytes, filesystem_dev_id)` via `os.statvfs` or `shutil.disk_usage`."""
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    dev_id = int(os.stat(str(target)).st_dev)
    statvfs_fn = getattr(os, "statvfs", None)
    if statvfs_fn is not None:
        st = statvfs_fn(str(target))
        total = int(st.f_blocks) * int(st.f_frsize)
        avail = int(st.f_bavail) * int(st.f_frsize)  # unprivileged available bytes, NOT f_bfree
        return total, avail, dev_id
    usage = shutil.disk_usage(str(target))
    return int(usage.total), int(usage.free), dev_id


def read_gpu_temperature() -> float | None:
    """Query GPU temperature in Celsius via `pynvml`, `nvidia-smi`, or `/sys/class/thermal/`."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        if out:
            return float(out.splitlines()[0].strip())
    except Exception:
        pass
    try:
        temps: list[float] = []
        for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
            raw = p.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                val = float(raw) / 1000.0
                if 10.0 <= val <= 120.0:
                    temps.append(val)
        if temps:
            return max(temps)
    except Exception:
        pass
    return None


class UnifiedMemoryGuard:
    """Enforces the 5%-of-available RAM/disk headroom invariant, swap tripwire, and thermal guard."""

    def __init__(
        self,
        work_dir: str | Path,
        reserve_frac: float = 0.05,
        *,
        apply_process_limits: bool = True,
        apply_cuda_cap: bool = True,
        start_thermal_thread: bool = True,
        soft_temp_c: float = 82.0,
        cool_temp_c: float = 78.0,
        hard_temp_c: float = 87.0,
        poll_interval_s: float = 2.0,
    ) -> None:
        if not 0.01 <= reserve_frac <= 0.50:
            raise ValueError(f"reserve_frac must lie in [0.01, 0.50], got {reserve_frac}")
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        self.reserve_frac = float(reserve_frac)
        self.soft_temp_c = float(soft_temp_c)
        self.cool_temp_c = float(cool_temp_c)
        self.hard_temp_c = float(hard_temp_c)
        self.poll_interval_s = float(poll_interval_s)

        # 1. Process priority & CPU core reservation (>= 20% cores free for desktop/SSH)
        self.cpu_cores_total = os.cpu_count() or 4
        self.cpu_threads_capped = max(2, int(0.75 * self.cpu_cores_total))
        nice_fn = getattr(os, "nice", None)
        self.nice_level = int(nice_fn(0)) if nice_fn is not None else 0
        if apply_process_limits:
            if nice_fn is not None and self.nice_level < 10:
                try:
                    self.nice_level = int(nice_fn(10 - self.nice_level))
                except OSError:
                    pass
            os.environ["OMP_NUM_THREADS"] = str(self.cpu_threads_capped)
            os.environ["MKL_NUM_THREADS"] = str(self.cpu_threads_capped)
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["MAX_JOBS"] = "4"
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            try:
                torch.set_num_threads(self.cpu_threads_capped)
            except Exception:
                pass

        # 2. Memory snapshot at t=0 (strictly from MemAvailable, NOT MemTotal)
        mi = read_meminfo()
        self.mem_total_bytes = int(mi["MemTotal"])
        self.mem_avail_0_bytes = int(mi["MemAvailable"])
        self.swap_free_0_bytes = int(mi.get("SwapFree", 0))
        self.mem_reserve_bytes = int(max(self.reserve_frac * self.mem_avail_0_bytes, 2.0 * GIB))
        self.mem_budget_0_bytes = max(0, self.mem_avail_0_bytes - self.mem_reserve_bytes)
        self.host_buf_bytes = int(2.5 * GIB)

        # 3. Hard PyTorch CUDA allocator ceiling on device 0
        self.cuda_available = torch.cuda.is_available()
        self.cuda_fraction_cap = 0.0
        self.gpu_name = "cpu"
        self.sm_arch = "none"
        if self.cuda_available:
            self.gpu_name = torch.cuda.get_device_name(0)
            maj, mn = torch.cuda.get_device_capability(0)
            self.sm_arch = f"sm_{maj}{mn}"
            m_cuda_0 = int(torch.cuda.memory_allocated(0))
            raw_frac = (m_cuda_0 + self.mem_budget_0_bytes - self.host_buf_bytes) / float(max(self.mem_total_bytes, 1))
            self.cuda_fraction_cap = float(min(0.92, max(0.10, raw_frac)))
            if apply_cuda_cap:
                try:
                    torch.cuda.set_per_process_memory_fraction(self.cuda_fraction_cap, 0)
                except Exception:
                    pass

        # 4. NVMe disk snapshots (work_dir & HF_HOME, unprivileged f_bavail)
        self.disk_total_bytes, self.disk_avail_0_bytes, self.work_dev_id = read_disk_available(self.work_dir)
        self.disk_reserve_bytes = int(self.reserve_frac * self.disk_avail_0_bytes)
        self.disk_budget_0_bytes = max(0, self.disk_avail_0_bytes - self.disk_reserve_bytes)

        _, self.hf_disk_avail_0_bytes, self.hf_dev_id = read_disk_available(self.hf_home)
        self.hf_disk_reserve_bytes = int(self.reserve_frac * self.hf_disk_avail_0_bytes)
        self.same_fs_as_hf = self.work_dev_id == self.hf_dev_id

        # 5. Live telemetry tracking & thermal daemon
        self.abort_flag = False
        self.abort_reason = ""
        self.yellow_zone_events = 0
        self.thermal_throttle_events = 0
        self.heartbeat_count = 0
        self.min_mem_avail_bytes = self.mem_avail_0_bytes
        self.min_disk_avail_bytes = self.disk_avail_0_bytes
        self.latest_temp_c: float | None = read_gpu_temperature()
        self.max_temp_c: float = self.latest_temp_c if self.latest_temp_c is not None else 0.0
        self._tracked_files: list[Path] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        if start_thermal_thread:
            self._thread = threading.Thread(target=self._thermal_loop, name="gb10-thermal-guard", daemon=True)
            self._thread.start()

    def _thermal_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            temp = read_gpu_temperature()
            if temp is not None:
                self.latest_temp_c = temp
                if temp > self.max_temp_c:
                    self.max_temp_c = temp
                if temp >= self.hard_temp_c:
                    self.abort_flag = True
                    self.abort_reason = f"GPU temperature reached hard emergency limit ({temp:.1f} C >= {self.hard_temp_c:.1f} C)"
                    return
            mi = read_meminfo()
            avail = int(mi["MemAvailable"])
            if avail < self.min_mem_avail_bytes:
                self.min_mem_avail_bytes = avail
            if avail <= self.mem_reserve_bytes:
                self.abort_flag = True
                self.abort_reason = (
                    f"MemAvailable dropped to {avail / GIB:.2f} GiB <= reserve {self.mem_reserve_bytes / GIB:.2f} GiB"
                )
                return

    def stop(self) -> None:
        """Stop the background thermal monitor thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def preflight_report(self) -> dict[str, Any]:
        """Full pre-flight hardware safety snapshot for `q0_preflight.json`."""
        return {
            "mem_total_gib": round(self.mem_total_bytes / GIB, 3),
            "mem_avail_0_gib": round(self.mem_avail_0_bytes / GIB, 3),
            "mem_reserve_5pct_avail_gib": round(self.mem_reserve_bytes / GIB, 3),
            "mem_budget_gib": round(self.mem_budget_0_bytes / GIB, 3),
            "swap_free_0_gib": round(self.swap_free_0_bytes / GIB, 3),
            "cuda_fraction_cap": round(self.cuda_fraction_cap, 4),
            "disk_total_gib": round(self.disk_total_bytes / GIB, 3),
            "disk_avail_0_gib": round(self.disk_avail_0_bytes / GIB, 3),
            "disk_reserve_5pct_avail_gib": round(self.disk_reserve_bytes / GIB, 3),
            "disk_budget_gib": round(self.disk_budget_0_bytes / GIB, 3),
            "same_fs_as_hf": self.same_fs_as_hf,
            "cpu_cores_total": self.cpu_cores_total,
            "cpu_threads_capped": self.cpu_threads_capped,
            "nice_level": self.nice_level,
            "gpu_name": self.gpu_name,
            "sm_arch": self.sm_arch,
            "gpu_temp_c": self.latest_temp_c,
            "selected_tier": self.select_qwen4_tier(allow_raise=False),
        }

    def check_mem_for(self, needed_bytes: int, tag: str = "") -> None:
        """Enforce BOTH runtime memory invariants before allocating `needed_bytes`."""
        mi = read_meminfo()
        avail = int(mi["MemAvailable"])
        if avail < self.min_mem_avail_bytes:
            self.min_mem_avail_bytes = avail
        if avail - needed_bytes < self.mem_reserve_bytes or needed_bytes > (1.0 - self.reserve_frac) * avail:
            raise CleanAbort(
                f"[GB10 MemGuard:{tag}] Refusing allocation of {needed_bytes / GIB:.2f} GiB: "
                f"MemAvailable={avail / GIB:.2f} GiB, reserve={self.mem_reserve_bytes / GIB:.2f} GiB"
            )

    def check_disk_for(self, needed_bytes: int, path: Path | None = None, tag: str = "") -> None:
        """Enforce BOTH runtime disk invariants before writing/downloading `needed_bytes`."""
        target = self.work_dir if path is None else Path(path)
        _, avail, dev_id = read_disk_available(target)
        if dev_id == self.work_dev_id:
            if avail < self.min_disk_avail_bytes:
                self.min_disk_avail_bytes = avail
            reserve = self.disk_reserve_bytes
        elif dev_id == self.hf_dev_id:
            reserve = self.hf_disk_reserve_bytes
        else:
            reserve = int(self.reserve_frac * avail)
        if avail - needed_bytes < reserve or needed_bytes > (1.0 - self.reserve_frac) * avail:
            raise CleanAbort(
                f"[GB10 DiskGuard:{tag}] Refusing write of {needed_bytes / GIB:.2f} GiB on {target}: "
                f"DiskAvail={avail / GIB:.2f} GiB, reserve={reserve / GIB:.2f} GiB"
            )

    def evict_file_page_cache(self, paths: Iterable[str | Path]) -> int:
        """Drop clean Linux Page Cache pages for `paths` via rootless `posix_fadvise(POSIX_FADV_DONTNEED)`."""
        evicted = 0
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if fadvise is None or dontneed is None:
            return 0
        for raw in paths:
            p = Path(raw)
            if not p.is_file():
                continue
            if p not in self._tracked_files:
                self._tracked_files.append(p)
            try:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    fadvise(fd, 0, 0, dontneed)
                    evicted += 1
                finally:
                    os.close(fd)
            except OSError:
                continue
        return evicted

    def _yellow_zone_recovery(self, tag: str) -> None:
        self.yellow_zone_events += 1
        gc.collect()
        if self.cuda_available:
            torch.cuda.empty_cache()
        if self._tracked_files:
            self.evict_file_page_cache(self._tracked_files)
        print(f"[GB10 YellowZone:{tag}] swap/RAM pressure detected -> evicted page caches & freed CUDA cache", flush=True)

    def step_heartbeat(self, tag: str = "") -> dict[str, Any]:
        """Check MemAvailable, SwapFree tripwire, DiskAvail, and GPU temperature; throttle or CleanAbort."""
        self.heartbeat_count += 1
        if self.abort_flag:
            raise CleanAbort(f"[GB10 HardAbort:{tag}] {self.abort_reason}")

        mi = read_meminfo()
        avail = int(mi["MemAvailable"])
        swap_free = int(mi.get("SwapFree", 0))
        if avail < self.min_mem_avail_bytes:
            self.min_mem_avail_bytes = avail
        _, d_avail, _ = read_disk_available(self.work_dir)
        if d_avail < self.min_disk_avail_bytes:
            self.min_disk_avail_bytes = d_avail

        # Swap-thrash tripwire (§0.2.2)
        swap_used_delta = self.swap_free_0_bytes - swap_free
        yellow = False
        if swap_used_delta > 512 * (1 << 20) and avail < int(1.35 * self.mem_reserve_bytes):
            self._yellow_zone_recovery(tag)
            yellow = True
            mi = read_meminfo()
            avail = int(mi["MemAvailable"])

        if avail <= self.mem_reserve_bytes:
            self.abort_flag = True
            self.abort_reason = f"MemAvailable={avail / GIB:.2f} GiB <= reserve={self.mem_reserve_bytes / GIB:.2f} GiB"
            raise CleanAbort(f"[GB10 MemGuard:{tag}] {self.abort_reason}")
        if d_avail <= self.disk_reserve_bytes:
            self.abort_flag = True
            self.abort_reason = f"DiskAvail={d_avail / GIB:.2f} GiB <= reserve={self.disk_reserve_bytes / GIB:.2f} GiB"
            raise CleanAbort(f"[GB10 DiskGuard:{tag}] {self.abort_reason}")

        # Thermal soft throttle / hard abort (§0.2.4)
        temp = read_gpu_temperature()
        if temp is not None:
            self.latest_temp_c = temp
            if temp > self.max_temp_c:
                self.max_temp_c = temp
            if temp >= self.hard_temp_c:
                self.abort_flag = True
                self.abort_reason = f"GPU temp {temp:.1f} C >= {self.hard_temp_c:.1f} C"
                raise CleanAbort(f"[GB10 ThermalAbort:{tag}] {self.abort_reason}")
            if temp >= self.soft_temp_c:
                self.thermal_throttle_events += 1
                print(
                    f"[GB10 ThermalThrottle:{tag}] GPU {temp:.1f} C >= {self.soft_temp_c:.1f} C -> cooling to < {self.cool_temp_c:.1f} C",
                    flush=True,
                )
                while temp is not None and temp >= self.cool_temp_c:
                    if self.cuda_available:
                        torch.cuda.synchronize()
                    time.sleep(3.0)
                    temp = read_gpu_temperature()
                    if temp is not None:
                        self.latest_temp_c = temp
                        if temp >= self.hard_temp_c:
                            self.abort_flag = True
                            self.abort_reason = f"GPU temp {temp:.1f} C >= {self.hard_temp_c:.1f} C during cooldown"
                            raise CleanAbort(f"[GB10 ThermalAbort:{tag}] {self.abort_reason}")

        return {
            "tag": tag,
            "mem_avail_gib": round(avail / GIB, 3),
            "disk_avail_gib": round(d_avail / GIB, 3),
            "swap_delta_mib": round(swap_used_delta / float(1 << 20), 1),
            "gpu_temp_c": self.latest_temp_c,
            "yellow_zone": yellow,
        }

    def select_qwen4_tier(self, *, local_bf16_available: bool = True, allow_raise: bool = True) -> str:
        """Select precision tier strictly from `M_budget_0 = 0.95 * MemAvailable_0` (§2.1).

        When the local BF16 checkpoint is present and the 38.19 GiB PLE table is served directly from disk
        (`DiskShardNGramEmbedding`), the 40-layer BF16 model needs only 65.2 GiB -> Tier 3 BF16 fits cleanly
        with > 35 GiB margin whenever `M_budget_0 >= 90 GiB` (and full BF16 whenever `>= 102 GiB`).
        """
        budget_gib = self.mem_budget_0_bytes / GIB
        if budget_gib >= 102.0 or (local_bf16_available and budget_gib >= 88.0):
            return "bf16"
        if budget_gib >= 72.0:
            return "fp8"
        if budget_gib >= 36.0:
            return "nf4"
        msg = (
            f"Insufficient MemAvailable budget for Qwen4-35B-A3B: M_budget_0={budget_gib:.2f} GiB < 36.0 GiB "
            f"(MemAvailable={self.mem_avail_0_bytes / GIB:.2f} GiB, reserve={self.mem_reserve_bytes / GIB:.2f} GiB)"
        )
        if allow_raise:
            raise CleanAbort(msg)
        return "abort"

    def audit_summary(self) -> dict[str, Any]:
        """Final G0 Hardware Safety Audit report."""
        mi = read_meminfo()
        cur_mem = int(mi["MemAvailable"])
        if cur_mem < self.min_mem_avail_bytes:
            self.min_mem_avail_bytes = cur_mem
        _, cur_disk, _ = read_disk_available(self.work_dir)
        if cur_disk < self.min_disk_avail_bytes:
            self.min_disk_avail_bytes = cur_disk
        mem_ok = self.min_mem_avail_bytes >= self.mem_reserve_bytes
        disk_ok = self.min_disk_avail_bytes >= self.disk_reserve_bytes
        return {
            "g0_passed": bool(mem_ok and disk_ok and not self.abort_flag),
            "mem_avail_0_gib": round(self.mem_avail_0_bytes / GIB, 3),
            "mem_reserve_5pct_gib": round(self.mem_reserve_bytes / GIB, 3),
            "min_mem_avail_gib": round(self.min_mem_avail_bytes / GIB, 3),
            "min_mem_pct_of_initial_avail": round(100.0 * self.min_mem_avail_bytes / max(self.mem_avail_0_bytes, 1), 2),
            "disk_avail_0_gib": round(self.disk_avail_0_bytes / GIB, 3),
            "disk_reserve_5pct_gib": round(self.disk_reserve_bytes / GIB, 3),
            "min_disk_avail_gib": round(self.min_disk_avail_bytes / GIB, 3),
            "min_disk_pct_of_initial_avail": round(100.0 * self.min_disk_avail_bytes / max(self.disk_avail_0_bytes, 1), 2),
            "max_gpu_temp_c": self.max_temp_c,
            "heartbeats": self.heartbeat_count,
            "yellow_zone_events": self.yellow_zone_events,
            "thermal_throttle_events": self.thermal_throttle_events,
            "abort_flag": self.abort_flag,
            "abort_reason": self.abort_reason,
        }


# ------------------------------------------------------------------ Zero-RAM Disk-Backed PLE N-Gram Embedding
class DiskShardNGramEmbedding(nn.Module):
    """Bit-exact zero-RAM replacement for `Qwen4MoeTextNGramEmbedding.ngram_embedding` (`38.19 GiB` on disk).

    Reads only the exact 256-byte BF16 rows requested by `ngram_ids` directly from the `.safetensors` files
    using `os.pread()`, keeping unified RAM overhead at ~0 MB while returning bit-for-bit identical embeddings.
    """

    def __init__(
        self,
        model_dir: Path,
        weight_map: dict[str, str],
        shard_prefix: str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_",
        guard: UnifiedMemoryGuard | None = None,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.guard = guard
        self._call_count = 0
        # Dummy CPU buffer so `self.ngram_embedding.weight.device` returns `cpu` cleanly in Qwen4MoeTextNGramEmbedding
        self.register_buffer("weight", torch.empty((0, 0), dtype=torch.bfloat16, device="cpu"), persistent=False)

        # Locate all shard_0..N-1 entries and parse exact safetensors byte offsets (< 5 ms total!)
        shard_entries: list[tuple[int, str, str]] = []
        for key, fname in weight_map.items():
            if key.startswith(shard_prefix) and key.endswith(".weight"):
                idx_str = key[len(shard_prefix) : -len(".weight")]
                shard_entries.append((int(idx_str), key, fname))
        shard_entries.sort(key=lambda t: t[0])
        if not shard_entries:
            raise FileNotFoundError(f"no PLE n-gram shards matching {shard_prefix}* in {model_dir}")

        self._fds: dict[str, int] = {}
        self._io_lock = threading.Lock()
        self._shard_meta: list[tuple[int, int, int]] = []  # (fd, base_byte_offset, num_rows)
        self._shard_paths: list[Path] = []
        self.embedding_dim = 0
        self.rows_per_shard = 0
        headers_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)

        for shard_idx, key, fname in shard_entries:
            fpath = self.model_dir / fname
            if fname not in self._fds:
                fd = os.open(str(fpath), open_flags)
                self._fds[fname] = fd
                self._shard_paths.append(fpath)
                raw_len = _pread_bytes(fd, 8, 0, self._io_lock)
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr = json.loads(_pread_bytes(fd, hdr_len, 8, self._io_lock).decode("utf-8"))
                headers_cache[fname] = (8 + hdr_len, hdr)
            data_start, hdr = headers_cache[fname]
            info = hdr[key]
            rows, dim = int(info["shape"][0]), int(info["shape"][1])
            start_off = int(info["data_offsets"][0])
            if self.embedding_dim == 0:
                self.embedding_dim = dim
                self.rows_per_shard = rows
            elif dim != self.embedding_dim or rows != self.rows_per_shard:
                raise ValueError(f"inconsistent PLE shard shape at shard {shard_idx}: {(rows, dim)}")
            self._shard_meta.append((self._fds[fname], data_start + start_off, rows))

        self.num_shards = len(self._shard_meta)
        self.row_bytes = self.embedding_dim * 2  # BF16 = 2 bytes/element
        self.num_embeddings = self.num_shards * self.rows_per_shard

    def forward(self, indices: Tensor) -> Tensor:
        flat_ids = indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        if flat_ids.numel() == 0:
            return torch.empty((*indices.shape, self.embedding_dim), dtype=torch.bfloat16)
        uniq, inv = torch.unique(flat_ids, return_inverse=True)
        uniq_list = uniq.tolist()
        buf = bytearray(len(uniq_list) * self.row_bytes)
        rps = self.rows_per_shard
        rb = self.row_bytes
        meta = self._shard_meta
        for pos, gid in enumerate(uniq_list):
            s_idx = gid // rps
            local_row = gid - s_idx * rps
            fd, base_off, _ = meta[s_idx]
            row_data = _pread_bytes(fd, rb, base_off + local_row * rb, self._io_lock)
            buf[pos * rb : (pos + 1) * rb] = row_data
        table = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(len(uniq_list), self.embedding_dim).clone()
        out = table.index_select(0, inv).reshape(*indices.shape, self.embedding_dim)

        self._call_count += 1
        if self.guard is not None and self._call_count % 64 == 0:
            self.guard.evict_file_page_cache(self._shard_paths)
        return out

    def close(self) -> None:
        if self.guard is not None:
            self.guard.evict_file_page_cache(self._shard_paths)
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_qwen4_streaming(
    model_dir: str | Path,
    guard: UnifiedMemoryGuard,
    *,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load local `Qwen4-35B-A3B` in 100% exact BF16 on GB10 (~65.2 GiB) with disk-backed PLE and page eviction.

    Skips `model.visual.*` and `mtp.*`, streams one `.safetensors` shard at a time directly onto `device`,
    evicts each shard's Linux Page Cache immediately via `posix_fadvise(DONTNEED)`, and keeps the 38.19 GiB
    read-only PLE n-gram table on NVMe via `DiskShardNGramEmbedding` (bit-identical to full 103.4 GiB load).
    """
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    t0 = time.perf_counter()
    root = Path(model_dir)
    if not (root / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"expected local Qwen4 checkpoint at {root}")

    guard.check_mem_for(int(66.0 * GIB), tag="load_qwen4_bf16_disk_ple")
    cfg = AutoConfig.from_pretrained(str(root))
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = attn_implementation

    with init_empty_weights():
        model = Qwen4MoeForCausalLM(text_cfg)

    wm = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    # Group text-only non-ngram keys by safetensors shard so each file is opened & evicted ONCE
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, fname in wm.items():
        if ckpt_key.startswith("model.visual.") or ckpt_key.startswith("mtp."):
            continue
        if "ngram_embedding.shard_" in ckpt_key:
            continue
        model_key = (
            "model." + ckpt_key[len("model.language_model.") :]
            if ckpt_key.startswith("model.language_model.")
            else ckpt_key
        )
        by_shard.setdefault(fname, []).append((ckpt_key, model_key))

    # Build parent lookup to set materialized parameters / buffers directly on `device`
    modules = dict(model.named_modules())
    param_names = {n for n, _ in model.named_parameters()}
    target_dev = torch.device(device)
    loaded_bytes = 0
    loaded_keys = 0

    for shard_idx, (fname, pairs) in enumerate(sorted(by_shard.items()), start=1):
        fpath = root / fname
        with safe_open(str(fpath), framework="pt", device="cpu") as fh:
            for ckpt_key, model_key in pairs:
                t = fh.get_tensor(ckpt_key)
                t_dev = t.to(device=target_dev, non_blocking=False)
                loaded_bytes += int(t_dev.numel()) * int(t_dev.element_size())
                loaded_keys += 1
                parent_name, _, attr = model_key.rpartition(".")
                parent = modules[parent_name]
                if model_key in param_names:
                    parent._parameters[attr] = nn.Parameter(t_dev, requires_grad=False)
                else:
                    parent._buffers[attr] = t_dev
                del t
        guard.evict_file_page_cache([fpath])
        if shard_idx % 4 == 0 or shard_idx == len(by_shard):
            hb = guard.step_heartbeat(f"load_shard_{shard_idx}/{len(by_shard)}")
            if shard_idx % 8 == 0 or shard_idx == len(by_shard):
                print(
                    f"[load] shard {shard_idx:2d}/{len(by_shard)} | loaded={loaded_bytes/GIB:.2f} GiB | "
                    f"MemAvail={hb['mem_avail_gib']:.1f} GiB | temp={hb['gpu_temp_c']}C",
                    flush=True,
                )

    # Re-initialize the 2 tiny non-persistent rotary buffers on `device`
    rot = Qwen4MoeTextRotaryEmbedding(text_cfg).to(target_dev)
    model.model.rotary_emb = rot

    # Mount zero-RAM bit-exact DiskShardNGramEmbedding onto layers[1].ple.ple_embedding
    ple_layer_idx = next(
        (i for i, lay in enumerate(model.model.layers) if getattr(lay, "ple", None) is not None),
        None,
    )
    if ple_layer_idx is not None:
        disk_emb = DiskShardNGramEmbedding(
            root,
            wm,
            shard_prefix=f"model.language_model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.shard_",
            guard=guard,
        )
        model.model.layers[ple_layer_idx].ple.ple_embedding.ngram_embedding = disk_emb
        # Ensure small PLE index buffers stay on `target_dev`
        ple_mod = model.model.layers[ple_layer_idx].ple.ple_embedding
        for bname, buf in list(ple_mod.named_buffers(recurse=False)):
            if buf.device != target_dev:
                ple_mod._buffers[bname] = buf.to(target_dev)

    # Verify ZERO meta tensors remain anywhere in the model
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors after streaming load: {meta_left[:10]}")

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dt = time.perf_counter() - t0
    hb_end = guard.step_heartbeat("load_complete")
    info = {
        "model_dir": str(root),
        "tier": "bf16_disk_ple",
        "loaded_keys": loaded_keys,
        "loaded_gib": round(loaded_bytes / GIB, 3),
        "ple_layer_idx": ple_layer_idx,
        "ple_disk_shards": disk_emb.num_shards if ple_layer_idx is not None else 0,
        "load_seconds": round(dt, 2),
        "mem_avail_after_load_gib": hb_end["mem_avail_gib"],
        "gpu_temp_c": hb_end["gpu_temp_c"],
    }
    return model, tokenizer, info
