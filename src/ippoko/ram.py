"""Whether a local voice model fits this Mac's RAM: the total it needs to run at all, and the free RAM to load it now."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from enum import Enum

from ippoko.config import DEFAULT_SPEECH_MODEL
from ippoko.models import SPEECH_CATALOG, UTILITY_MODEL, LocalModelChoice, find_local_model, known_download_size

BYTES_PER_GIB = 1024**3
SYSTEM_RESERVE_GB = 8.0  # macOS, a browser, at least one coding agent, Kokoro and the app itself
FREE_RAM_HEADROOM_GB = 2.0  # kept free on top of what a switch adds
DEFAULT_SPEECH_RAM_MB = 500


@dataclass(frozen=True)
class SystemMemory:
    total_bytes: int  # 0 = unknown
    available_bytes: int | None = None  # None = unknown

    @property
    def total_gb(self) -> float:
        return self.total_bytes / BYTES_PER_GIB

    @property
    def available_gb(self) -> float | None:
        return None if self.available_bytes is None else self.available_bytes / BYTES_PER_GIB


class FitStatus(Enum):
    OK = "ok"
    WARN_LOW_AVAILABLE = "warn_low_available"
    BLOCKED_TOTAL_RAM = "blocked_total_ram"


@dataclass(frozen=True)
class LocalModelFit:
    status: FitStatus
    min_total_gb: int  # 0 = fits any Mac (the utility model) or not judged yet (unknown size)
    additional_gb: int  # RAM the switch adds on top of what is loaded now
    projected_total_gb: float  # what the Mac needs in all with the model loaded, before rounding up
    total_ram_gb: float
    available_ram_gb: float | None


def utility_model_ram_gb(model_id: str = UTILITY_MODEL, *, disk_bytes: int = 0) -> int:
    """RAM of the always-on tools & vision model, from the catalog or its weights; 0 = unknown."""
    choice = find_local_model(model_id) or LocalModelChoice(id=model_id, label=model_id, engine="mlx", repo=model_id)
    return effective_ram_gb(choice, disk_bytes=disk_bytes)


def speech_ram_mb_for(speech_model_id: str, *, disk_bytes: int = 0) -> int:
    if known := next((c.ram_mb for c in SPEECH_CATALOG if c.id == speech_model_id), 0):
        return known
    return round(disk_bytes / 1e6) if disk_bytes > 0 else DEFAULT_SPEECH_RAM_MB


def default_speech_model(memory: SystemMemory | None = None) -> str:
    """The speech model setup picks for this Mac: Whisper Base on 8 GB, Whisper Small otherwise."""
    if memory is not None and memory.total_bytes > 0 and memory.total_gb <= 8.5:
        return "mlx-community/whisper-base.en-mlx"
    return DEFAULT_SPEECH_MODEL


def effective_ram_gb(choice: LocalModelChoice, *, disk_bytes: int = 0) -> int:
    """RAM a model needs loaded: its catalog figure, else its weights plus context and buffers; 0 = unknown."""
    if choice.ram_gb > 0:
        return choice.ram_gb
    weights = known_download_size(choice.repo) or disk_bytes
    return round(weights / 1e9 + 2) if weights else 0


def _needed_gb(ram_gb: int, utility_ram_gb: int, speech_ram_mb: int) -> float:
    return max(0, utility_ram_gb) + ram_gb + (speech_ram_mb or DEFAULT_SPEECH_RAM_MB) / 1000.0 + SYSTEM_RESERVE_GB


def min_machine_ram_gb(
    ram_gb: int,
    *,
    is_utility: bool,
    utility_ram_gb: int | None = None,
    speech_ram_mb: int = DEFAULT_SPEECH_RAM_MB,
) -> int:
    """The smallest Mac (total GB) that runs a model next to the always-on model, speech and everyday apps; 0 = any."""
    if is_utility or ram_gb <= 0:
        return 0
    util_gb = utility_model_ram_gb() if utility_ram_gb is None else utility_ram_gb
    return math.ceil(_needed_gb(ram_gb, util_gb, speech_ram_mb))


def assess_local_model_fit(
    candidate_ram_gb: int,
    *,
    candidate_is_utility: bool,
    current_ram_gb: int,
    current_is_utility: bool,
    memory: SystemMemory,
    utility_ram_gb: int | None = None,
    speech_ram_mb: int = DEFAULT_SPEECH_RAM_MB,
) -> LocalModelFit:
    util_gb = utility_model_ram_gb() if utility_ram_gb is None else max(0, utility_ram_gb)

    def fit(status: FitStatus, min_total: int = 0, additional: int = 0) -> LocalModelFit:
        projected = _needed_gb(candidate_ram_gb, util_gb, speech_ram_mb) if min_total else 0.0
        return LocalModelFit(status, min_total, additional, projected, memory.total_gb, memory.available_gb)

    if candidate_is_utility or candidate_ram_gb <= 0:
        return fit(FitStatus.OK)
    min_total = min_machine_ram_gb(candidate_ram_gb, is_utility=False, utility_ram_gb=util_gb, speech_ram_mb=speech_ram_mb)
    if memory.total_bytes > 0 and memory.total_gb < min_total:
        return fit(FitStatus.BLOCKED_TOTAL_RAM, min_total)
    current_extra = 0 if current_is_utility else max(0, current_ram_gb)
    additional = max(0, candidate_ram_gb - current_extra)
    available = memory.available_gb
    if additional > 0 and available is not None and available < additional + FREE_RAM_HEADROOM_GB:
        return fit(FitStatus.WARN_LOW_AVAILABLE, min_total, additional)
    return fit(FitStatus.OK, min_total, additional)


def read_system_memory() -> SystemMemory:
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        total = 0
    return SystemMemory(total, _darwin_available_bytes(total) if sys.platform == "darwin" and total > 0 else None)


def _darwin_available_bytes(total_bytes: int) -> int | None:
    """What Activity Monitor counts as not used (app + wired + compressed memory), from the Mach kernel."""
    import ctypes

    class VMStatistics64(ctypes.Structure):
        _fields_ = [
            ("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
            ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
            ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
            ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64),
            ("faults", ctypes.c_uint64), ("cow_faults", ctypes.c_uint64),
            ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64), ("purges", ctypes.c_uint64),
            ("purgeable_count", ctypes.c_uint32), ("speculative_count", ctypes.c_uint32),
            ("decompressions", ctypes.c_uint64), ("compressions", ctypes.c_uint64),
            ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
            ("compressor_page_count", ctypes.c_uint32), ("throttled_count", ctypes.c_uint32),
            ("external_page_count", ctypes.c_uint32), ("internal_page_count", ctypes.c_uint32),
            ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ]

    host_vm_info64 = 4
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
        lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        host = lib.mach_host_self()
        try:
            stats, page_size = VMStatistics64(), ctypes.c_size_t(0)
            count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int32))
            if lib.host_statistics64(host, host_vm_info64, ctypes.byref(stats), ctypes.byref(count)) != 0:
                return None
            if lib.host_page_size(host, ctypes.byref(page_size)) != 0 or page_size.value == 0:
                return None
        finally:
            lib.mach_port_deallocate(ctypes.c_uint32.in_dll(lib, "mach_task_self_").value, host)
    except (OSError, AttributeError, ValueError):
        return None
    pages = max(0, stats.internal_page_count - stats.purgeable_count) + stats.wire_count + stats.compressor_page_count
    return max(0, total_bytes - pages * page_size.value)
