"""48L Expert-Tied Loop wrapper (`Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2`) with
HorizonKV-safe CacheList/HorizonQwen4LayerCache mask handling and split Pass-1/Pass-2 execution.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import (
    Attention,
    GatedDeltaNet,
    GatedResidual,
    MLP,
    _inject,
)

from loop_hkv.load_v2 import DEFAULT_COMPACT_MODEL, load_speed_d3_v2_p0
from loop_hkv.ple_stream import DEFAULT_PLE_BF16_DIR

def _env_path(name: str) -> Optional[Path]:
    val = os.environ.get(name)
    return Path(val) if val else None


DEFAULT_SIDECAR_V2: Optional[Path] = _env_path("LOOP_HKV_SIDECAR_PATH")
DEFAULT_SIDECAR_V2_UNC: Optional[Path] = _env_path("LOOP_HKV_SIDECAR_UNC_PATH")
DEFAULT_MODEL_UNC: Optional[Path] = _env_path("LOOP_HKV_MODEL_UNC_DIR")


def _rms(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.sqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps)


def _unwrap_attn_cache_for_mask(attn_cache: Any) -> Any:
    """Fix CacheList vs HorizonQwen4LayerCache incompatibility when computing attention mask."""
    if attn_cache is None:
        return None
    if isinstance(attn_cache, CacheList):
        return attn_cache[0]
    return attn_cache


class FullPass2LayerMLX(nn.Module):
    """Independent BF16 Pass-2 layer sharing ONLY frozen `base_layer.mlp.switch_mlp`."""

    def __init__(self, text_args: Any, layer_idx: int):
        super().__init__()
        self.layer_type = text_args.layer_types[layer_idx]
        self.top_k = int(text_args.num_experts_per_tok)
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(text_args)
        else:
            self.self_attn = Attention(text_args)
        self.gate = nn.Linear(text_args.hidden_size, text_args.num_experts, bias=False)
        self.shared_expert = MLP(text_args.hidden_size, text_args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(text_args.hidden_size, 1, bias=False)
        self.attn_hyper_connection = GatedResidual(text_args)
        self.mlp_hyper_connection = GatedResidual(text_args)

    def __call__(
        self,
        base_layer: nn.Module,
        h: mx.array,
        *,
        mask: mx.array | str | None,
        conv_mask: mx.array | None,
        cache: Any | None,
    ) -> mx.array:
        x, inject = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)
        h = _inject(h, x, inject)

        x, inject = self.mlp_hyper_connection(h)
        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        idx = mx.stop_gradient(idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        routed = (base_layer.mlp.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        sh = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return _inject(h, routed + sh, inject)


class AdaptiveExitGateMLX(nn.Module):
    def __init__(self, hidden_size: int = 2048, streams: int = 4, gate_rank: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.streams = streams
        self.gate_down = nn.Linear(hidden_size * 2, gate_rank, bias=True)
        self.gate_head = mx.zeros((gate_rank,), dtype=mx.float32)
        self.gate_bias = mx.full((1, 1, streams, 1), -1.1, dtype=mx.float32)

    def __call__(self, p1_exit: mx.array, p2_exit: mx.array) -> tuple[mx.array, mx.array]:
        B, S, _ = p1_exit.shape
        s0 = p1_exit.astype(mx.float32).reshape(B, S, self.streams, self.hidden_size)
        sr = p2_exit.astype(mx.float32).reshape(B, S, self.streams, self.hidden_size)
        diff = sr - s0
        n0 = s0 / _rms(s0)
        nd = diff / _rms(diff)
        h_g = nn.silu(self.gate_down(mx.concatenate([n0, nd], axis=-1)))
        logit = mx.sum(h_g * self.gate_head[None, None, None, :], axis=-1, keepdims=True) + self.gate_bias
        g = mx.sigmoid(logit)
        blended = s0 + g * diff
        return blended.reshape(B, S, self.streams * self.hidden_size).astype(p1_exit.dtype), g


class LoopMiMiMoModel(nn.Module):
    """Expert-tied 48L Loop-MiMiMo model compatible with both stock KVCache and HorizonKV."""

    def __init__(
        self,
        base_model: nn.Module,
        sidecar_path: Optional[Path | str] = None,
        *,
        core_start: int = 16,
        core_end: int = 24,
        pass2_layers: Optional[list[nn.Module]] = None,
        exit_gate: Optional[nn.Module] = None,
        num_passes: int = 2,
        fixed_gate_one: Optional[bool] = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.args = base_model.args
        self.num_passes = int(num_passes)
        self.last_mean_gate: float | None = None
        tc = base_model.args.text

        if sidecar_path is not None:
            weights, meta = mx.load(str(sidecar_path), return_metadata=True)
            self.core_start = int(meta.get("core_start", core_start))
            self.core_end = int(meta.get("core_end", core_end))
            self.sidecar_meta = dict(meta)
            self.pass2_layers = [
                FullPass2LayerMLX(tc, lid) for lid in range(self.core_start, self.core_end)
            ]
            self.exit_gate = AdaptiveExitGateMLX(tc.hidden_size, tc.hc_count, 32)
            p2_items = [(k[len("p2.") :], v) for k, v in weights.items() if k.startswith("p2.")]
            eg_items = [(k[len("eg.") :], v.astype(mx.float32)) for k, v in weights.items() if k.startswith("eg.")]
            for i, pl in enumerate(self.pass2_layers):
                pref = f"{i}."
                sub = [(k[len(pref) :], v) for k, v in p2_items if k.startswith(pref)]
                pl.load_weights(sub, strict=True)
            if eg_items:
                self.exit_gate.load_weights(eg_items, strict=True)
            if fixed_gate_one is None:
                # Auto-detect v2 fixed-gate sidecar from metadata or bias magnitude
                gm = str(meta.get("gate_mode", "")).lower()
                if gm in ("fixed_one", "g1", "1"):
                    self.fixed_gate_one = True
                elif not eg_items:
                    self.fixed_gate_one = True
                else:
                    self.fixed_gate_one = False
            else:
                self.fixed_gate_one = bool(fixed_gate_one)
            self.eval()
            mx.eval(self.pass2_layers, self.exit_gate)
        else:
            # Synthetic / pre-constructed mode (for unit tests)
            self.core_start = int(core_start)
            self.core_end = int(core_end)
            self.sidecar_meta = {}
            self.pass2_layers = pass2_layers if pass2_layers is not None else []
            self.exit_gate = exit_gate
            self.fixed_gate_one = True if fixed_gate_one is None else bool(fixed_gate_one)

    @property
    def n_base_layers(self) -> int:
        return len(self.base_model.model.layers)

    @property
    def n_pass2_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def n_total_slots(self) -> int:
        return self.n_base_layers + self.n_pass2_layers

    def make_stock_cache(self) -> list[Any]:
        """Standard mlx_lm cache list (40 base + 8 Pass-2 KVCache/ArraysCache)."""
        caches = list(self.base_model.make_cache())
        if self.num_passes <= 1:
            return caches
        for lid in range(self.core_start, self.core_end):
            layer = self.base_model.model.layers[lid]
            if getattr(layer, "layer_type", None) == "full_attention":
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(ArraysCache(2 if getattr(layer, "ple", None) is None else 4))
        return caches

    def make_cache(self) -> list[Any]:
        return self.make_stock_cache()

    def _compute_masks(self, h: mx.array, base_cache: list[Any]) -> tuple[Any, Any]:
        inner = self.base_model.model
        first_attn = getattr(inner, "first_attention", None)
        first_lin = getattr(inner, "first_linear", None)
        if first_attn is not None and base_cache[first_attn] is not None:
            ac = _unwrap_attn_cache_for_mask(base_cache[first_attn])
            mask = create_attention_mask(h, cache=ac)
        else:
            mask = create_attention_mask(h, cache=None)
        conv_mask = (
            create_ssm_mask(h, cache=base_cache[first_lin])
            if first_lin is not None and base_cache[first_lin] is not None
            else None
        )
        return mask, conv_mask

    def _logits_from_hidden(self, h: mx.array) -> mx.array:
        inner = self.base_model.model
        out = inner.hyper_connection_mixer(h)
        if self.args.text.tie_word_embeddings:
            return inner.embed_tokens.as_linear(out)
        return self.base_model.lm_head(out)

    def _run_base_layer(self, lid: int, h: mx.array, mask: Any, conv_mask: Any, cache: Any, inputs: mx.array) -> mx.array:
        return self.base_model.model.layers[lid](h, mask=mask, conv_mask=conv_mask, cache=cache, ids=inputs)

    def _top8_router_entropy(self, lid: int, h: mx.array) -> mx.array:
        """Compute last-token top-8 MoE router entropy strictly BEFORE executing layer `lid`."""
        lyr = self.base_model.model.layers[lid]
        x_mlp, _ = lyr.mlp_hyper_connection(h[:, -1:, :])
        r_logits = lyr.mlp.gate(x_mlp.astype(mx.float32))[0, 0]
        k = min(8, int(r_logits.shape[-1]))
        vals = mx.topk(r_logits, k)
        p = mx.softmax(vals, axis=-1)
        return -mx.sum(p * mx.log(mx.maximum(p, 1e-12)))

    def extract_p1_mean_hidden(self, p1_exit: mx.array) -> mx.array:
        """Extract 1D float32 mean hidden state `[hidden_size]` across Hyper-Connection streams at last token."""
        inner = self.base_model.model
        hc = int(inner.hc)
        d = int(self.args.text.hidden_size)
        return p1_exit[0, -1, :].reshape(hc, d).astype(mx.float32).mean(axis=0)

    def _check_pass2_offset_alignment(
        self,
        seq_len: int,
        base_cache: list[Any],
        p2_cache: list[Any],
    ) -> None:
        """Guard against silent RoPE corruption if Pass-2 cache offset disagrees with Base QSA cache offset."""
        base_off: Optional[int] = None
        for c in base_cache:
            ac = _unwrap_attn_cache_for_mask(c)
            if ac is not None and hasattr(ac, "offset"):
                base_off = int(ac.offset)
                break
        if base_off is None:
            return
        expected_p2_off = base_off - int(seq_len)
        for c in p2_cache:
            ac = _unwrap_attn_cache_for_mask(c)
            if ac is not None and hasattr(ac, "offset"):
                p2_off = int(ac.offset)
                if p2_off != expected_p2_off:
                    raise ValueError(
                        f"Pass-2 cache offset ({p2_off}) is misaligned with Base QSA cache offset "
                        f"({expected_p2_off} before chunk S={seq_len}); rebuild cache or run full T2 catch-up."
                    )
                break

    def forward_pass1_to_exit(
        self,
        inputs: mx.array,
        base_cache: list[Any],
        *,
        return_router_ents: bool = False,
    ) -> tuple[Any, ...]:
        """Run stem + Pass-1 (`L0..core_end-1`) once.

        Returns `(p1_exit, mask, conv_mask)` by default, or
        `(p1_exit, mask, conv_mask, router_ents)` when `return_router_ents=True`.
        """
        inner = self.base_model.model
        h = inner.embed_tokens(inputs)
        mask, conv_mask = self._compute_masks(h, base_cache)
        h = mx.tile(h, (1, 1, inner.hc))
        router_ents: list[mx.array] = []
        for lid in range(self.core_end):
            if return_router_ents and lid >= self.core_start:
                router_ents.append(self._top8_router_entropy(lid, h))
            h = self._run_base_layer(lid, h, mask, conv_mask, base_cache[lid], inputs)
        if return_router_ents:
            return h, mask, conv_mask, router_ents
        return h, mask, conv_mask

    def forward_tail(
        self,
        inputs: mx.array,
        h: mx.array,
        base_cache: list[Any],
        mask: Any,
        conv_mask: Any,
    ) -> mx.array:
        """Run tail (`L_core_end..N-1`) and output logits."""
        for lid in range(self.core_end, self.n_base_layers):
            h = self._run_base_layer(lid, h, mask, conv_mask, base_cache[lid], inputs)
        return self._logits_from_hidden(h)

    def forward_pass2_and_tail(
        self,
        inputs: mx.array,
        p1_exit: mx.array,
        base_cache: list[Any],
        p2_cache: list[Any],
        mask: Any,
        conv_mask: Any,
        *,
        use_pass2: bool = True,
    ) -> mx.array:
        """Run Pass-2 (`core_start..core_end-1`) + exit gate + tail (`core_end..N-1`)."""
        if not use_pass2:
            self.last_mean_gate = 0.0
            return self.forward_tail(inputs, p1_exit, base_cache, mask, conv_mask)

        self._check_pass2_offset_alignment(int(inputs.shape[1]), base_cache, p2_cache)

        layers = self.base_model.model.layers
        h2 = p1_exit
        for i, lid in enumerate(range(self.core_start, self.core_end)):
            h2 = self.pass2_layers[i](
                layers[lid],
                h2,
                mask=mask,
                conv_mask=conv_mask,
                cache=p2_cache[i] if i < len(p2_cache) else None,
            )

        if self.fixed_gate_one or self.exit_gate is None:
            h = h2
            self.last_mean_gate = 1.0
        else:
            h, g = self.exit_gate(p1_exit, h2)
            self.last_mean_gate = float(mx.mean(g).item())

        return self.forward_tail(inputs, h, base_cache, mask, conv_mask)

    def forward_all(
        self,
        inputs: mx.array,
        cache: Optional[list[Any]] = None,
        *,
        use_pass2: bool = True,
    ) -> mx.array:
        n_base = self.n_base_layers
        n_p2 = self.n_pass2_layers
        if cache is None:
            base_cache = [None] * n_base
            p2_cache = [None] * n_p2
        else:
            base_cache = cache[:n_base]
            p2_cache = cache[n_base:]
        p1_exit, mask, conv_mask = self.forward_pass1_to_exit(inputs, base_cache)
        return self.forward_pass2_and_tail(
            inputs, p1_exit, base_cache, p2_cache, mask, conv_mask, use_pass2=use_pass2
        )

    def __call__(self, inputs: mx.array, cache: Optional[list[Any]] = None) -> mx.array:
        return self.forward_all(inputs, cache=cache, use_pass2=(self.num_passes > 1))


def iter_all_qsa_layers(model: LoopMiMiMoModel) -> Iterator[tuple[str, int, int, nn.Module]]:
    """Yield all full-attention (QSA) layers in TRUE forward execution order:
    `(kind, orig_layer_idx, cache_slot_idx, module)` where `kind` is `'base'` or `'pass2'`.
    For standard 48L Qwen4-loop-MiMiMo (`cs=16, ce=24`), this yields 12 layers:
      base L3, L7, L11, L15, L19, L23 -> pass2 L19 (slot 43), L23 (slot 47) -> base L27, L31, L35, L39.
    """
    layers = model.base_model.model.layers
    n_base = len(layers)
    cs, ce = model.core_start, model.core_end

    for lid in range(ce):
        lyr = layers[lid]
        if getattr(lyr, "layer_type", None) == "full_attention":
            yield ("base", lid, lid, lyr)

    for i, lid in enumerate(range(cs, ce)):
        pl = model.pass2_layers[i]
        if getattr(pl, "layer_type", None) == "full_attention":
            yield ("pass2", lid, n_base + i, pl)

    for lid in range(ce, n_base):
        lyr = layers[lid]
        if getattr(lyr, "layer_type", None) == "full_attention":
            yield ("base", lid, lid, lyr)


def load_loop_model(
    model_dir: Optional[Path | str] = DEFAULT_COMPACT_MODEL,
    sidecar_path: Optional[Path | str] = DEFAULT_SIDECAR_V2,
    ple_bf16_dir: Optional[Path | str] = DEFAULT_PLE_BF16_DIR,
    *,
    io_mode: str = "pread16_cached",
    cache_mb: int = 0,
    fixed_gate_one: Optional[bool] = None,
    num_passes: int = 2,
) -> tuple[LoopMiMiMoModel, dict[str, Any], Any]:
    """Load 48L Speed-D3 v2 MLX backbone with 0-RAM SSD-streaming BF16 PLE + Pass-2 sidecar."""
    missing = [
        (flag, env)
        for val, flag, env in (
            (model_dir, "model_dir", "LOOP_HKV_MODEL_DIR"),
            (sidecar_path, "sidecar_path", "LOOP_HKV_SIDECAR_PATH"),
            (ple_bf16_dir, "ple_bf16_dir", "LOOP_HKV_PLE_DIR"),
        )
        if val is None
    ]
    if missing:
        msg = ", ".join(f"{f} (env {e})" for f, e in missing)
        raise ValueError(f"Missing required model path(s): {msg}. Pass them explicitly or set the env vars.")
    for val, flag in ((model_dir, "model_dir"), (sidecar_path, "sidecar_path"), (ple_bf16_dir, "ple_bf16_dir")):
        p = Path(val)
        if not p.exists():
            raise FileNotFoundError(f"{flag} does not exist: {p}")

    base_model, config, stream_ple = load_speed_d3_v2_p0(
        model_dir=model_dir,
        ple_bf16_dir=ple_bf16_dir,
        io_mode=io_mode,
        cache_mb=cache_mb,
    )
    model = LoopMiMiMoModel(
        base_model,
        sidecar_path=sidecar_path,
        fixed_gate_one=fixed_gate_one,
        num_passes=num_passes,
    )
    return model, config, stream_ple
