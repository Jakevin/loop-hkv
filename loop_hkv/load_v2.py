"""Zero-PLE-RAM loader for Speed-D3 v2 (Phase P0).
Streams quantized backbone weights from SpeedD3-Balanced-MLX shard by shard,
skipping all 48 quantized 20B PLE keys and substituting StreamingNGramEmbedding.
"""
import gc
import json
import os
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
from mlx_lm.models.qwen4_exp import Model, ModelArgs
import numpy as np

from loop_hkv.ple_stream import DEFAULT_PLE_BF16_DIR, StreamingNGramEmbedding

DEFAULT_BALANCED_MODEL: Optional[Path] = (
    Path(os.environ["LOOP_HKV_BALANCED_MODEL_DIR"]) if os.environ.get("LOOP_HKV_BALANCED_MODEL_DIR") else None
)
DEFAULT_COMPACT_MODEL: Optional[Path] = (
    Path(os.environ["LOOP_HKV_MODEL_DIR"]) if os.environ.get("LOOP_HKV_MODEL_DIR") else None
)


def rademacher_sign(shape: tuple[int, ...], seed: int) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.choice([-1.0, 1.0], size=shape).astype(np.float32), dtype=mx.bfloat16)


def hadamard_rotate_blocks(x: mx.array, sign: mx.array) -> mx.array:
    nb, bsz = sign.shape
    orig_shape = x.shape
    xr = x.reshape(*orig_shape[:-1], nb, bsz) * sign
    hr = mx.hadamard_transform(xr.astype(mx.float32)).astype(x.dtype)
    return hr.reshape(orig_shape)


class RHTSwitchGLU(nn.Module):
    """SwitchGLU wrapper applying Block-128 Hadamard rotation before 2-bit gate/up/down."""

    def __init__(self, switch_mlp: nn.Module, sign_in: mx.array, sign_mid: mx.array):
        super().__init__()
        self.switch_mlp = switch_mlp
        self._sign_in = sign_in
        self._sign_mid = sign_mid

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_rot = hadamard_rotate_blocks(x, self._sign_in)
        x_exp = mx.expand_dims(x_rot, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, indices)
        x_up = self.switch_mlp.up_proj(x_exp, idx, sorted_indices=do_sort)
        x_gate = self.switch_mlp.gate_proj(x_exp, idx, sorted_indices=do_sort)
        mid = self.switch_mlp.activation(x_up, x_gate)
        mid_rot = hadamard_rotate_blocks(mid, self._sign_mid)
        out = self.switch_mlp.down_proj(mid_rot, idx, sorted_indices=do_sort)
        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        return out.squeeze(-2)


def load_speed_d3_v2_p0(
    model_dir: Optional[Path | str] = DEFAULT_BALANCED_MODEL,
    ple_bf16_dir: Optional[Path | str] = DEFAULT_PLE_BF16_DIR,
    *,
    io_mode: str = "pread16_cached",
    cache_mb: int = 0,
) -> tuple[Model, dict, StreamingNGramEmbedding]:
    """Load SpeedD3-Balanced backbone with 0-RAM SSD-streaming BF16 PLE."""
    if model_dir is None:
        raise ValueError("model_dir is required (pass explicitly or set LOOP_HKV_MODEL_DIR).")
    if ple_bf16_dir is None:
        raise ValueError("ple_bf16_dir is required (pass explicitly or set LOOP_HKV_PLE_DIR).")
    model_path = Path(model_dir)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    model_args = ModelArgs.from_dict(config)
    model = Model(model_args)

    # Swap out 20B PLE table BEFORE quantize/eval so zero PLE GPU buffers are ever allocated
    stream_ple = StreamingNGramEmbedding(
        model_args.text,
        ple_layer_index=0,
        ple_bf16_dir=ple_bf16_dir,
        io_mode=io_mode,
        cache_mb=cache_mb,
    )
    model.model.layers[1].ple.ple_embedding = stream_ple

    qcfg = config.get("quantization")
    if qcfg is not None:
        def class_predicate(path: str, mod: nn.Module):
            if path in qcfg:
                return qcfg[path]
            return False

        nn.quantize(
            model,
            group_size=int(qcfg["group_size"]),
            bits=int(qcfg["bits"]),
            mode=qcfg.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    expected_keys = {k for k, _ in tree_flatten(model.parameters())}
    shard_files = sorted(model_path.glob("model-*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No model-*.safetensors shards found in {model_path}")

    skipped_ple_keys = 0
    loaded_keys: set[str] = set()
    unexpected_keys: set[str] = set()

    for wf in shard_files:
        shard_weights = mx.load(str(wf))
        filtered = []
        for k, v in shard_weights.items():
            if ".ple.ple_embedding.ngram_embedding." in k:
                skipped_ple_keys += 1
                continue
            if k not in expected_keys:
                unexpected_keys.add(k)
                continue
            filtered.append((k, v))
            loaded_keys.add(k)
        if filtered:
            model.load_weights(filtered, strict=False)
        del shard_weights, filtered
        gc.collect()

    missing_keys = expected_keys - loaded_keys
    assert skipped_ple_keys in (0, 21, 48), f"Expected 0, 21, or 48 skipped PLE keys, got {skipped_ple_keys}"
    assert not unexpected_keys, f"Unexpected weight keys: {sorted(unexpected_keys)[:10]}"
    assert not missing_keys, f"Missing weight keys: {sorted(missing_keys)[:10]}"

    rht_layers = config.get("rht_layers", [])
    for lid in rht_layers:
        s_in = rademacher_sign((16, 128), seed=1000 + int(lid))
        s_mid = rademacher_sign((4, 128), seed=2000 + int(lid))
        model.model.layers[int(lid)].mlp.switch_mlp = RHTSwitchGLU(
            model.model.layers[int(lid)].mlp.switch_mlp, s_in, s_mid
        )

    model.eval()
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()

    active_gb = mx.get_active_memory() / 1e9
    print(
        f"[load_speed_d3_v2_p0] Loaded {len(loaded_keys)} weights (skipped {skipped_ple_keys} PLE, rht={len(rht_layers)}L) "
        f"| io_mode={io_mode} cache_mb={cache_mb} | mlx_active={active_gb:.2f} GB",
        flush=True,
    )
    return model, config, stream_ple
