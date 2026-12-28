"""Loop-HKV: HorizonKV NVMe Direct-I/O L4 for 48L Qwen4-35B-A3B-loop-MiMiMo."""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.3"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "attach_loop_hkv": ("loop_hkv.attach", "attach_loop_hkv"),
    "hydrate_pass2_cache": ("loop_hkv.attach", "hydrate_pass2_cache"),
    "make_loop_horizonkv_cache": ("loop_hkv.attach", "make_loop_horizonkv_cache"),
    "decode_loop_hkv": ("loop_hkv.engine", "decode_loop_hkv"),
    "generate_loop_hkv": ("loop_hkv.engine", "generate_loop_hkv"),
    "prefill_loop_hkv": ("loop_hkv.engine", "prefill_loop_hkv"),
    "LoopMiMiMoModel": ("loop_hkv.model", "LoopMiMiMoModel"),
    "iter_all_qsa_layers": ("loop_hkv.model", "iter_all_qsa_layers"),
    "load_loop_model": ("loop_hkv.model", "load_loop_model"),
    "AdaptiveLoopBanditRouter": ("loop_hkv.router", "AdaptiveLoopBanditRouter"),
    "ZeroProbe24DRouter": ("loop_hkv.router", "ZeroProbe24DRouter"),
    "uncertainty_features_from_logits": ("loop_hkv.router", "uncertainty_features_from_logits"),
    "close_loop_cache": ("loop_hkv.session", "close_loop_cache"),
    "load_loop_session": ("loop_hkv.session", "load_loop_session"),
    "loop_cache_stats": ("loop_hkv.session", "loop_cache_stats"),
    "save_loop_session": ("loop_hkv.session", "save_loop_session"),
    "snapshot_loop_cache": ("loop_hkv.session", "snapshot_loop_cache"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
