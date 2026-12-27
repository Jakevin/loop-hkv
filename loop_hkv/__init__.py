"""Loop-HKV: HorizonKV NVMe Direct-I/O L4 for 48L Qwen4-35B-A3B-loop-MiMiMo."""

__version__ = "0.1.1"

from loop_hkv.attach import attach_loop_hkv, hydrate_pass2_cache, make_loop_horizonkv_cache
from loop_hkv.engine import decode_loop_hkv, generate_loop_hkv, prefill_loop_hkv
from loop_hkv.model import LoopMiMiMoModel, iter_all_qsa_layers, load_loop_model
from loop_hkv.router import (
    AdaptiveLoopBanditRouter,
    ZeroProbe24DRouter,
    uncertainty_features_from_logits,
)
from loop_hkv.session import (
    close_loop_cache,
    load_loop_session,
    loop_cache_stats,
    save_loop_session,
    snapshot_loop_cache,
)

__all__ = [
    "__version__",
    "LoopMiMiMoModel",
    "load_loop_model",
    "iter_all_qsa_layers",
    "attach_loop_hkv",
    "make_loop_horizonkv_cache",
    "hydrate_pass2_cache",
    "save_loop_session",
    "load_loop_session",
    "snapshot_loop_cache",
    "close_loop_cache",
    "loop_cache_stats",
    "prefill_loop_hkv",
    "decode_loop_hkv",
    "generate_loop_hkv",
    "ZeroProbe24DRouter",
    "AdaptiveLoopBanditRouter",
    "uncertainty_features_from_logits",
]
