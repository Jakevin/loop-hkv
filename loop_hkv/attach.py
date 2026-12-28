"""Zero-weight-copy HorizonKV attachment for 48L Loop-MiMiMo (`10 base + 2 Pass-2` QSA layers)
with unified 12-layer staggered async prefetch phasing in TRUE forward execution order.
"""
from __future__ import annotations

import uuid
import weakref
from pathlib import Path
from typing import Any, Optional, Union

from mlx_lm.models.cache import ArraysCache
from palimpsest.mlx_x0.qwen4_hkv import (
    HorizonQwen4Attention,
    HorizonQwen4LayerCache,
    close_qwen4_cache,
)

from loop_hkv.model import LoopMiMiMoModel, iter_all_qsa_layers


def ensure_qwen4_cache_compat() -> None:
    """Ensure HorizonQwen4LayerCache exposes mlx_lm cache protocol properties."""
    if not hasattr(HorizonQwen4LayerCache, "state"):
        HorizonQwen4LayerCache.state = property(
            lambda self: [
                x
                for x in (
                    self.hot_k,
                    self.hot_v,
                    self.kv_tail_k,
                    self.kv_tail_v,
                    self.idx_tail,
                    self._dec_k,
                    self._dec_v,
                )
                if x is not None
            ]
        )
    if not hasattr(HorizonQwen4LayerCache, "nbytes"):
        HorizonQwen4LayerCache.nbytes = property(lambda self: self.gpu_kv_bytes())
    if not hasattr(HorizonQwen4LayerCache, "size"):
        HorizonQwen4LayerCache.size = lambda self: int(self.offset)
    if not hasattr(HorizonQwen4LayerCache, "empty"):
        HorizonQwen4LayerCache.empty = lambda self: self.offset == 0
    if not hasattr(HorizonQwen4LayerCache, "is_trimmable"):
        HorizonQwen4LayerCache.is_trimmable = lambda self: False


def _make_single_qsa_cache(
    args: Any,
    *,
    slot: int,
    exec_rank: int,
    n_qsa: int,
    disk_dir: Optional[Path],
    hot_window: int,
    refresh_interval: int,
    async_prefetch: bool,
    session_cipher: Optional[Any],
    exact_select: bool = False,
) -> HorizonQwen4LayerCache:
    dp = (Path(disk_dir) / f"L{slot:02d}") if disk_dir is not None else None
    phase_j = (exec_rank * max(1, int(refresh_interval))) // max(1, n_qsa)
    return HorizonQwen4LayerCache(
        n_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        idx_dim=args.indexer_head_dim,
        compress_ratio=args.indexer_compress_ratio,
        disk_path=dp,
        hot_window=hot_window,
        refresh_interval=refresh_interval,
        refresh_phase=phase_j,
        flush_phase=exec_rank,
        async_prefetch=async_prefetch,
        _session_cipher=session_cipher,
        _layer_cipher=session_cipher.for_layer(slot) if session_cipher is not None else None,
        exact_select=exact_select,
    )


def make_loop_horizonkv_cache(
    model: LoopMiMiMoModel,
    *,
    disk_dir: Optional[Path | str] = None,
    hot_window: int = 512,
    refresh_interval: int = 16,
    async_prefetch: bool = True,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    lazy_pass2: bool = False,
    exact_select: bool = False,
) -> list[Any]:
    """Create a 48-slot Loop-HKV cache list (`0..39` base + `40..47` Pass-2).

    All 12 QSA layers receive unified staggered refresh/flush phases ordered by
    TRUE forward execution order (`base 3..23 -> pass2 19,23 -> base 27..39`).
    If `lazy_pass2=True`, Pass-2 cache slots (`40..47`) are initialized as `None`
    and hydrated on demand via `hydrate_pass2_cache(model, caches)` only if T2 fires.
    """
    ensure_qwen4_cache_compat()
    args = model.args.text
    n_base = model.n_base_layers
    n_p2 = model.n_pass2_layers
    cs, ce = model.core_start, model.core_end

    qsa_exec = list(iter_all_qsa_layers(model))
    n_qsa = len(qsa_exec)
    exec_rank_by_slot = {slot: rank for rank, (_, _, slot, _) in enumerate(qsa_exec)}

    dp_root = Path(disk_dir) if disk_dir is not None else None
    if dp_root is not None:
        dp_root.mkdir(parents=True, exist_ok=True)

    sc: Optional[Any] = None
    if encrypt_l4 or encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        sc = L4SessionCipher(master_key=encryption_key)

    caches: list[Any] = [None] * (n_base + n_p2)
    try:
        # Base layers 0..N-1
        base_layers = model.base_model.model.layers
        for lid, lyr in enumerate(base_layers):
            if getattr(lyr, "layer_type", None) == "full_attention":
                caches[lid] = _make_single_qsa_cache(
                    args,
                    slot=lid,
                    exec_rank=exec_rank_by_slot[lid],
                    n_qsa=n_qsa,
                    disk_dir=dp_root,
                    hot_window=hot_window,
                    refresh_interval=refresh_interval,
                    async_prefetch=async_prefetch,
                    session_cipher=sc,
                    exact_select=exact_select,
                )
            else:
                caches[lid] = ArraysCache(2 if getattr(lyr, "ple", None) is None else 4)

        # Pass-2 layers (slots N..N+(ce-cs)-1)
        if not lazy_pass2:
            for i, lid in enumerate(range(cs, ce)):
                slot = n_base + i
                pl = model.pass2_layers[i]
                if getattr(pl, "layer_type", None) == "full_attention":
                    caches[slot] = _make_single_qsa_cache(
                        args,
                        slot=slot,
                        exec_rank=exec_rank_by_slot[slot],
                        n_qsa=n_qsa,
                        disk_dir=dp_root,
                        hot_window=hot_window,
                        refresh_interval=refresh_interval,
                        async_prefetch=async_prefetch,
                        session_cipher=sc,
                        exact_select=exact_select,
                    )
                else:
                    base_lyr = base_layers[lid]
                    caches[slot] = ArraysCache(2 if getattr(base_lyr, "ple", None) is None else 4)
    except Exception:
        close_qwen4_cache(caches)
        raise
    finally:
        if sc is not None:
            sc.release()

    # Record lazy metadata on the list? Keep plain list; caller reads model._loop_hkv_info
    return caches


def hydrate_pass2_cache(
    model: LoopMiMiMoModel,
    caches: list[Any],
    *,
    disk_dir: Optional[Path | str] = None,
    hot_window: Optional[int] = None,
    refresh_interval: Optional[int] = None,
    async_prefetch: bool = True,
    exact_select: Optional[bool] = None,
) -> list[Any]:
    """Lazily allocate Pass-2 cache slots (`core_start..core_end-1`) when T2 is triggered."""
    info = getattr(model, "_loop_hkv_info", {})
    n_base = model.n_base_layers
    cs, ce = model.core_start, model.core_end
    if all(caches[n_base + i] is not None for i in range(ce - cs)):
        return caches

    args = model.args.text
    eff_hw = int(info.get("hot_window", 512) if hot_window is None else hot_window)
    eff_ri = int(info.get("refresh_interval", 16) if refresh_interval is None else refresh_interval)
    eff_exact = bool(info.get("exact_select", False) if exact_select is None else exact_select)

    # Inherit session disk_dir from the first disk-backed base QSA cache if not passed
    dp_root: Optional[Path] = Path(disk_dir) if disk_dir is not None else None
    if dp_root is None:
        for c in caches[:n_base]:
            if isinstance(c, HorizonQwen4LayerCache) and c.disk_path is not None:
                dp_root = Path(c.disk_path).parent
                break

    qsa_exec = list(iter_all_qsa_layers(model))
    n_qsa = len(qsa_exec)
    exec_rank_by_slot = {slot: rank for rank, (_, _, slot, _) in enumerate(qsa_exec)}

    base_layers = model.base_model.model.layers
    for i, lid in enumerate(range(cs, ce)):
        slot = n_base + i
        if caches[slot] is not None:
            continue
        pl = model.pass2_layers[i]
        if getattr(pl, "layer_type", None) == "full_attention":
            caches[slot] = _make_single_qsa_cache(
                args,
                slot=slot,
                exec_rank=exec_rank_by_slot[slot],
                n_qsa=n_qsa,
                disk_dir=dp_root,
                hot_window=eff_hw,
                refresh_interval=eff_ri,
                async_prefetch=async_prefetch,
                session_cipher=None,
                exact_select=eff_exact,
            )
        else:
            caches[slot] = ArraysCache(2 if getattr(base_layers[lid], "ple", None) is None else 4)
    return caches


def attach_loop_hkv(
    model: LoopMiMiMoModel,
    *,
    nvme_dir: Optional[Union[str, Path]] = None,
    hot_window: int = 512,
    refresh_interval: int = 16,
    async_prefetch: bool = True,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    lazy_pass2: bool = False,
    exact_select: bool = False,
) -> LoopMiMiMoModel:
    """Wrap ALL 12 QSA full-attention layers (`10 base + 2 Pass-2`) with HorizonQwen4Attention.

    Zero weight copy. Installs `model.make_cache()` returning a 48-slot Loop-HKV cache list
    with unified 12-layer staggered async NVMe prefetch phases in true execution order.
    """
    if encrypt_l4 and nvme_dir is None:
        raise ValueError("encrypt_l4=True requires `nvme_dir=...` (NVMe L4 mode).")
    if lazy_pass2 and (encrypt_l4 or encryption_key is not None):
        raise ValueError(
            "lazy_pass2=True cannot yet be combined with encrypt_l4=True/encryption_key "
            "(fail-closed to prevent unencrypted Pass-2 hydration)."
        )

    ensure_qwen4_cache_compat()
    patched_base = 0
    patched_pass2 = 0
    for kind, _orig_lid, _slot, mod in iter_all_qsa_layers(model):
        if not isinstance(mod.self_attn, HorizonQwen4Attention):
            mod.self_attn = HorizonQwen4Attention(mod.self_attn)
        if kind == "base":
            patched_base += 1
        else:
            patched_pass2 += 1

    base_nvme = Path(nvme_dir) if nvme_dir is not None else None
    norm_key: Optional[bytearray] = None
    if encrypt_l4 or encryption_key is not None:
        from horizonkv.crypto import _import_aesgcm, normalize_l4_key

        _import_aesgcm()
        if encryption_key is not None:
            norm_key = normalize_l4_key(encryption_key)

    model_ref = weakref.ref(model)

    def _make_cache() -> list[Any]:
        m = model_ref()
        if m is None:
            raise ReferenceError("Attached LoopMiMiMoModel was garbage-collected")
        session_dir = (base_nvme / f"lhkv_{uuid.uuid4().hex[:8]}") if base_nvme is not None else None
        return make_loop_horizonkv_cache(
            m,
            disk_dir=session_dir,
            hot_window=hot_window,
            refresh_interval=refresh_interval,
            async_prefetch=async_prefetch,
            encrypt_l4=bool(encrypt_l4 or encryption_key is not None),
            encryption_key=norm_key,
            lazy_pass2=lazy_pass2,
            exact_select=exact_select,
        )

    model.make_cache = _make_cache
    model._loop_hkv_info = {
        "patched_base_qsa": patched_base,
        "patched_pass2_qsa": patched_pass2,
        "patched_total_qsa": patched_base + patched_pass2,
        "nvme_dir": str(base_nvme) if base_nvme is not None else None,
        "hot_window": int(hot_window),
        "refresh_interval": int(refresh_interval),
        "async_prefetch": bool(async_prefetch),
        "encrypt_l4": bool(encrypt_l4 or encryption_key is not None),
        "lazy_pass2": bool(lazy_pass2),
        "exact_select": bool(exact_select),
    }
    return model
