"""Session persistence, snapshot, close, and split Base/Pass-2 telemetry for Loop-HKV."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from palimpsest.mlx_x0.qwen4_hkv import (
    HorizonQwen4LayerCache,
    close_qwen4_cache,
    load_qwen4_session,
    save_qwen4_session,
)


def _exec_order_qsa_slots(n_base: int, core_start: int, core_end: int, caches: list[Any]) -> list[int]:
    """Return active HorizonQwen4LayerCache slot indices in TRUE forward execution order."""
    pre = [i for i in range(core_end) if i < len(caches) and isinstance(caches[i], HorizonQwen4LayerCache)]
    p2 = [i for i in range(n_base, len(caches)) if isinstance(caches[i], HorizonQwen4LayerCache)]
    post = [i for i in range(core_end, n_base) if i < len(caches) and isinstance(caches[i], HorizonQwen4LayerCache)]
    return pre + p2 + post


def _restagger_phases_exec_order(caches: list[Any], n_base: int, core_start: int, core_end: int) -> None:
    """Re-assign staggered refresh_phase / flush_phase in TRUE forward execution order after reload."""
    slots = _exec_order_qsa_slots(n_base, core_start, core_end, caches)
    n_qsa = len(slots)
    if n_qsa <= 1:
        return
    for rank, slot in enumerate(slots):
        c = caches[slot]
        ri = max(1, int(c.refresh_interval))
        c.refresh_phase = (rank * ri) // n_qsa
        c.flush_phase = rank


def loop_cache_stats(caches: list[Any], *, n_base: int = 40) -> dict[str, Any]:
    """Exact honest telemetry split by Base QSA (10L), Pass-2 QSA (2L), and GDN linear states."""
    base_hot = 0
    base_ws = 0
    p2_hot = 0
    p2_ws = 0
    lin_gpu = 0
    l4_host = 0
    l4_disk = 0
    base_disk = 0
    p2_disk = 0
    base_read = 0
    base_write = 0
    p2_read = 0
    p2_write = 0
    refresh_count = 0
    prefetch_hits = 0
    prefetch_wait_ms = 0.0
    max_offset = 0
    n_base_qsa = 0
    n_p2_qsa = 0

    for idx, c in enumerate(caches):
        if isinstance(c, HorizonQwen4LayerCache):
            max_offset = max(max_offset, int(c.offset))
            hb = c.hot_kv_bytes()
            wb = c.working_set_bytes()
            db = c.disk_bytes()
            rb = int(c._io_kv_read_bytes) + int(c._io_idx_read_bytes) + int(c._io_sbox_read_bytes)
            wrb = int(c._io_write_bytes)
            if idx < n_base:
                n_base_qsa += 1
                base_hot += hb
                base_ws += wb
                base_disk += db
                base_read += rb
                base_write += wrb
            else:
                n_p2_qsa += 1
                p2_hot += hb
                p2_ws += wb
                p2_disk += db
                p2_read += rb
                p2_write += wrb
            l4_host += c.host_bytes()
            l4_disk += db
            refresh_count += int(c._refresh_count)
            prefetch_hits += int(c._async_prefetch_hits)
            prefetch_wait_ms += float(c._async_prefetch_wait_ms)
        elif hasattr(c, "cache") and c.cache is not None:
            for x in c.cache:
                if x is not None and hasattr(x, "nbytes"):
                    lin_gpu += int(x.nbytes)

    base_qsa_gpu = base_hot + base_ws
    p2_qsa_gpu = p2_hot + p2_ws
    total_qsa_gpu = base_qsa_gpu + p2_qsa_gpu
    mib = 1024.0 * 1024.0
    return {
        "offset": max_offset,
        "n_base_qsa": n_base_qsa,
        "n_pass2_qsa": n_p2_qsa,
        "base_qsa_gpu_mib": round(base_qsa_gpu / mib, 3),
        "pass2_qsa_gpu_mib": round(p2_qsa_gpu / mib, 3),
        "total_qsa_gpu_mib": round(total_qsa_gpu / mib, 3),
        "gdn_gpu_mib": round(lin_gpu / mib, 3),
        "host_ram_mib": round(l4_host / mib, 3),
        "base_nvme_disk_mib": round(base_disk / mib, 3),
        "pass2_nvme_disk_mib": round(p2_disk / mib, 3),
        "nvme_l4_disk_mib": round(l4_disk / mib, 3),
        "base_l4_read_mib": round(base_read / mib, 3),
        "base_l4_write_mib": round(base_write / mib, 3),
        "pass2_l4_read_mib": round(p2_read / mib, 3),
        "pass2_l4_write_mib": round(p2_write / mib, 3),
        "l4_read_mib": round((base_read + p2_read) / mib, 3),
        "l4_write_mib": round((base_write + p2_write) / mib, 3),
        "refresh_count": refresh_count,
        "async_prefetch_hits": prefetch_hits,
        "async_prefetch_wait_ms": round(prefetch_wait_ms, 2),
    }


def snapshot_loop_cache(caches: list[Any]) -> list[Any]:
    """Lightweight fork of 48-slot Loop-HKV cache list (base + Pass-2)."""
    out: list[Any] = []
    for c in caches:
        if c is None:
            out.append(None)
        elif isinstance(c, HorizonQwen4LayerCache):
            out.append(c.snapshot())
        elif isinstance(c, ArraysCache):
            nc = ArraysCache(len(c.cache))
            nc.cache = [mx.contiguous(x) if x is not None else None for x in c.cache]
            if hasattr(c, "lengths") and c.lengths is not None:
                nc.lengths = mx.contiguous(c.lengths)
            if hasattr(c, "left_padding") and c.left_padding is not None:
                nc.left_padding = mx.contiguous(c.left_padding)
            out.append(nc)
        else:
            out.append(copy.deepcopy(c))
    return out


def save_loop_session(
    caches: list[Any],
    session_dir: Path | str,
    model_id: str = "Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2",
    *,
    n_base: int = 40,
    core_start: int = 16,
    core_end: int = 24,
    mode: str = "t2",
    model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Persist a 48-slot (or 40-slot T1) Loop-HKV NVMe session atomically (optional AES-256-GCM)."""
    sdir = Path(session_dir)
    # If Pass-2 slots are unused/None, save only base slots to avoid skewed-offset errors
    has_p2 = len(caches) > n_base and any(c is not None for c in caches[n_base:])
    active = caches if has_p2 else caches[:n_base]
    save_qwen4_session(
        active,
        sdir,
        model_id=model_id,
        model_fingerprint=model_fingerprint,
        encryption_key=encryption_key,
    )
    loop_meta = {
        "format": "loop_hkv_session",
        "version": 1,
        "model_id": model_id,
        "n_base": int(n_base),
        "core_start": int(core_start),
        "core_end": int(core_end),
        "n_slots_saved": len(active),
        "pass2_saved": bool(has_p2),
        "mode": mode,
    }
    (sdir / "loop_meta.json").write_text(json.dumps(loop_meta, indent=2) + "\n", encoding="utf-8")
    return sdir


def load_loop_session(
    session_dir: Path | str,
    *,
    refresh_interval: Optional[int] = None,
    expected_model_id: Optional[str] = None,
    expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
    async_prefetch: bool = True,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Reload a persisted Loop-HKV session immutably and restore execution-order staggered phasing."""
    sdir = Path(session_dir)
    lm_path = sdir / "loop_meta.json"
    loop_meta = json.loads(lm_path.read_text(encoding="utf-8")) if lm_path.exists() else {
        "n_base": 40,
        "core_start": 16,
        "core_end": 24,
        "pass2_saved": True,
    }
    caches = load_qwen4_session(
        sdir,
        refresh_interval=refresh_interval,
        expected_model_id=expected_model_id,
        expected_model_fingerprint=expected_model_fingerprint,
        async_prefetch=async_prefetch,
        encryption_key=encryption_key,
        require_encryption=require_encryption,
    )
    n_base = int(loop_meta["n_base"])
    cs = int(loop_meta["core_start"])
    ce = int(loop_meta["core_end"])
    _restagger_phases_exec_order(caches, n_base=n_base, core_start=cs, core_end=ce)
    return caches, loop_meta


def close_loop_cache(caches: list[Any]) -> None:
    """Close all active NVMe fds and crypto-shred ephemeral session keys safely."""
    live = [c for c in caches if c is not None]
    close_qwen4_cache(live)
