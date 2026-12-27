"""Chunked O(1)-GPU prefill, decode, and calibrated RL-1 dynamic depth routing engine for Loop-HKV.

Routing modes in `generate_loop_hkv`:
  - `"always_t2"`: Always execute full 48L (Pass-1 + Pass-2).
  - `"always_t1"`: Always exit at 40L Pass-1 (0.0 B Pass-2 GPU/NVMe when `lazy_pass2=True`).
  - `"bandit_rl1"`: Calibrated **Zero-Probe 24D** Exact-PG router at **Pass-1 L23 exit**
      (ZERO double-tail compute for open-ended generation!). If `candidate_ids` is passed
      (e.g. 4-way A/B/C/D MCQ), delegates to the MC-1070 calibrated `AdaptiveLoopBanditRouter`.
  - `"bandit_mc"`: Explicit 4-way multiple-choice MC-1070 router; requires `candidate_ids`.
  - `"bandit_margin"`: Uncalibrated top-1/top-2 probability margin heuristic using `mx.topk(..., 16)`.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from loop_hkv.attach import hydrate_pass2_cache
from loop_hkv.model import LoopMiMiMoModel
from loop_hkv.router import (
    AdaptiveLoopBanditRouter,
    DEFAULT_MC_ROUTER_WEIGHTS,
    DEFAULT_ZERO_PROBE_META,
    DEFAULT_ZERO_PROBE_WEIGHTS,
    ZeroProbe24DRouter,
)
from loop_hkv.session import close_loop_cache, loop_cache_stats, snapshot_loop_cache

DEFAULT_ROUTER_WEIGHTS = DEFAULT_MC_ROUTER_WEIGHTS


def _sample_next(logits_1d: mx.array, temperature: float = 0.0) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_1d).item())
    return int(mx.random.categorical(logits_1d / float(temperature)).item())


def prefill_loop_hkv(
    model: LoopMiMiMoModel,
    tokens: Sequence[int] | mx.array,
    caches: list[Any],
    *,
    chunk_size: int = 1024,
    use_pass2: bool = True,
    progress: bool = False,
) -> tuple[mx.array, dict[str, Any]]:
    """Chunked prefill keeping peak GPU memory flat even at 32K–128K tokens.

    Returns `(last_logits [V], prefill_stats)`.
    """
    if isinstance(tokens, mx.array):
        ids_np = np.asarray(tokens.tolist(), dtype=np.int32).reshape(-1)
    else:
        ids_np = np.asarray(list(tokens), dtype=np.int32).reshape(-1)
    n_tok = int(ids_np.size)
    if n_tok == 0:
        raise ValueError("Cannot prefill empty token sequence.")

    if use_pass2:
        hydrate_pass2_cache(model, caches)

    t0 = time.perf_counter()
    last_logits: Optional[mx.array] = None
    for s in range(0, n_tok, chunk_size):
        e = min(s + chunk_size, n_tok)
        chunk = mx.array(ids_np[s:e][None, :], dtype=mx.int32)
        logits = model.forward_all(chunk, cache=caches, use_pass2=use_pass2)
        last_logits = logits[0, -1, :]
        # Force evaluation and drop transient prefill graph per chunk
        mx.eval(last_logits, *[x for c in caches if c is not None and hasattr(c, "state") for x in c.state])
        if e < n_tok:
            mx.clear_cache()
        if progress and ((e - s == chunk_size and (e // chunk_size) % 8 == 0) or e == n_tok):
            dt = time.perf_counter() - t0
            print(
                f"  [prefill] {e:>7d}/{n_tok} ({e/max(dt,1e-6):7.1f} tok/s) | "
                f"active={mx.get_active_memory()/1e9:.2f}G peak={mx.get_peak_memory()/1e9:.2f}G",
                flush=True,
            )

    dt = time.perf_counter() - t0
    assert last_logits is not None
    stats = {
        "tokens": n_tok,
        "use_pass2": bool(use_pass2),
        "elapsed_s": round(dt, 3),
        "prefill_tok_s": round(n_tok / max(dt, 1e-6), 2),
        **loop_cache_stats(caches, n_base=model.n_base_layers),
    }
    return last_logits, stats


def decode_loop_hkv(
    model: LoopMiMiMoModel,
    first_logits: mx.array,
    caches: list[Any],
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    use_pass2: bool = True,
    eos_ids: Optional[set[int]] = None,
) -> tuple[list[int], dict[str, Any]]:
    """Autoregressive decode loop recording per-token latency percentiles."""
    gen: list[int] = []
    step_ms: list[float] = []
    logits = first_logits
    t_start = time.perf_counter()

    for step in range(max_tokens):
        nxt = _sample_next(logits, temperature=temperature)
        gen.append(nxt)
        if eos_ids and nxt in eos_ids:
            break
        if step + 1 >= max_tokens:
            break
        ts = time.perf_counter()
        x = mx.array([[nxt]], dtype=mx.int32)
        logits = model.forward_all(x, cache=caches, use_pass2=use_pass2)[0, -1, :]
        mx.eval(logits)
        step_ms.append((time.perf_counter() - ts) * 1000.0)

    total_s = time.perf_counter() - t_start
    arr = np.asarray(step_ms, dtype=np.float64) if step_ms else np.asarray([0.0])
    stats = {
        "gen_tokens": len(gen),
        "elapsed_s": round(total_s, 3),
        "decode_tok_s": round(len(step_ms) / max(float(arr.sum()) / 1000.0, 1e-6), 2) if step_ms else 0.0,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }
    return gen, stats


def _prefill_prefix_t1(model: LoopMiMiMoModel, prefix_np: np.ndarray, caches: list[Any], chunk_size: int) -> None:
    for s in range(0, prefix_np.size, chunk_size):
        e = min(s + chunk_size, prefix_np.size)
        ch = mx.array(prefix_np[s:e][None, :], dtype=mx.int32)
        logits_p1 = model.forward_all(ch, cache=caches, use_pass2=False)
        mx.eval(logits_p1)
        mx.clear_cache()


def generate_loop_hkv(
    model: LoopMiMiMoModel,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    caches: list[Any],
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    chunk_size: int = 1024,
    routing_mode: str = "always_t2",
    router: Optional[Any] = None,
    router_policy: str = "0.02",
    margin_threshold: float = 0.35,
    candidate_ids: Optional[Sequence[int]] = None,
    eos_ids: Optional[set[int]] = None,
) -> tuple[str, list[int], dict[str, Any]]:
    """Run prefill + optional RL-1 dynamic depth routing + decode over Loop-HKV."""
    valid_modes = ("always_t2", "always_t1", "bandit_rl1", "bandit_mc", "bandit_margin")
    if routing_mode not in valid_modes:
        raise ValueError(f"Unknown routing_mode={routing_mode!r}; expected one of {valid_modes}")
    if routing_mode == "bandit_mc" and not candidate_ids:
        raise ValueError("routing_mode='bandit_mc' requires `candidate_ids` (e.g. 4 token IDs for A/B/C/D).")

    use_mc_router = routing_mode == "bandit_mc" or (routing_mode == "bandit_rl1" and bool(candidate_ids))
    use_zero_probe = routing_mode == "bandit_rl1" and not candidate_ids
    route_info: dict[str, Any] = {"routing_mode": routing_mode, "used_pass2": routing_mode == "always_t2"}

    if routing_mode in ("always_t1", "always_t2"):
        use_p2 = routing_mode == "always_t2"
        last_logits, pf_stats = prefill_loop_hkv(
            model, prompt_ids, caches, chunk_size=chunk_size, use_pass2=use_p2
        )
    elif use_zero_probe:
        # Calibrated Zero-Probe 24D routing strictly at L23 exit (ZERO double-tail compute!)
        n_base = model.n_base_layers
        ids_np = np.asarray(list(prompt_ids), dtype=np.int32).reshape(-1)
        if ids_np.size == 0:
            raise ValueError("Cannot generate from empty prompt_ids.")
        t0 = time.perf_counter()
        if ids_np.size > chunk_size:
            _prefill_prefix_t1(model, ids_np[:-1], caches, chunk_size)
            last_tok = mx.array(ids_np[-1:][None, :], dtype=mx.int32)
        else:
            last_tok = mx.array(ids_np[None, :], dtype=mx.int32)

        p1_exit, mask, conv_mask, r_ent_list = model.forward_pass1_to_exit(
            last_tok, caches[:n_base], return_router_ents=True
        )
        p1_mean = model.extract_p1_mean_hidden(p1_exit)
        mx.eval(p1_exit, p1_mean, *r_ent_list)

        tr = time.perf_counter()
        zp_router = router if isinstance(router, ZeroProbe24DRouter) else ZeroProbe24DRouter(
            DEFAULT_ZERO_PROBE_WEIGHTS, DEFAULT_ZERO_PROBE_META, lam=router_policy
        )
        h_vec = np.asarray(p1_mean.tolist(), dtype=np.float64)
        e_vec = np.asarray([float(x.item()) for x in r_ent_list], dtype=np.float64)
        use_p2, prob = zp_router.should_loop(h_vec, e_vec)
        router_us = (time.perf_counter() - tr) * 1e6

        route_info.update(
            {
                "router_type": "zero_probe_24d",
                "router_policy": zp_router.lam,
                "used_pass2": bool(use_p2),
                "route_prob": round(float(prob), 4),
                "router_us": round(router_us, 1),
            }
        )

        if use_p2:
            hydrate_pass2_cache(model, caches)
            if ids_np.size > chunk_size:
                # Long-context catch-up: rebuild aligned 48-slot T2 caches so Pass-2 offsets match exactly
                route_info["long_ctx_t2_catchup"] = True
                close_loop_cache(caches)
                new_caches = model.make_cache()
                caches[:] = new_caches
                hydrate_pass2_cache(model, caches)
                last_logits, _ = prefill_loop_hkv(
                    model, ids_np, caches, chunk_size=chunk_size, use_pass2=True
                )
            else:
                # Single-chunk exact split: run Pass-2 + tail ONCE (zero double-tail, zero tail_snap!)
                last_logits = model.forward_pass2_and_tail(
                    last_tok,
                    p1_exit,
                    caches[:n_base],
                    caches[n_base:],
                    mask,
                    conv_mask,
                    use_pass2=True,
                )[0, -1, :]
                mx.eval(last_logits)
        else:
            last_logits = model.forward_tail(last_tok, p1_exit, caches[:n_base], mask, conv_mask)[0, -1, :]
            mx.eval(last_logits)

        dt = time.perf_counter() - t0
        pf_stats = {
            "tokens": int(ids_np.size),
            "use_pass2": bool(use_p2),
            "elapsed_s": round(dt, 3),
            "prefill_tok_s": round(int(ids_np.size) / max(dt, 1e-6), 2),
            **loop_cache_stats(caches, n_base=n_base),
        }
    else:
        # Post-tail logit routing: `bandit_mc` (4-way candidate_ids calibrated on MC-1070)
        # or `bandit_margin` (uncalibrated top-16 heuristic using mx.topk).
        n_base = model.n_base_layers
        ce = model.core_end
        ids_np = np.asarray(list(prompt_ids), dtype=np.int32).reshape(-1)
        if ids_np.size == 0:
            raise ValueError("Cannot generate from empty prompt_ids.")
        t0 = time.perf_counter()
        if ids_np.size > chunk_size:
            _prefill_prefix_t1(model, ids_np[:-1], caches, chunk_size)
            last_tok = mx.array(ids_np[-1:][None, :], dtype=mx.int32)
        else:
            last_tok = mx.array(ids_np[None, :], dtype=mx.int32)

        p1_exit, mask, conv_mask = model.forward_pass1_to_exit(last_tok, caches[:n_base])
        tail_snap = snapshot_loop_cache(caches[ce:n_base])
        t1_logits = model.forward_tail(last_tok, p1_exit, caches[:n_base], mask, conv_mask)[0, -1, :]
        mx.eval(t1_logits)

        tr = time.perf_counter()
        if use_mc_router:
            assert candidate_ids is not None
            cand_arr = mx.array(list(candidate_ids), dtype=mx.int32)
            cand_logits = t1_logits.astype(mx.float32)[cand_arr].tolist()
            mc_router = router if isinstance(router, AdaptiveLoopBanditRouter) else AdaptiveLoopBanditRouter(
                DEFAULT_MC_ROUTER_WEIGHTS, profile="mlx", lam=router_policy
            )
            use_p2, prob = mc_router.should_loop(cand_logits)
            r_type = "mc_4way_bandit"
        else:
            top16 = mx.topk(t1_logits.astype(mx.float32), min(16, int(t1_logits.shape[-1]))).tolist()
            vals = sorted(top16, reverse=True)
            m = max(vals)
            exps = [float(np.exp(v - m)) for v in vals]
            z = sum(exps)
            p1, p2 = exps[0] / z, exps[1] / z
            use_p2 = (p1 - p2) < margin_threshold
            prob = float(1.0 - (p1 - p2))
            r_type = "margin_heuristic_uncalibrated"
        router_us = (time.perf_counter() - tr) * 1e6

        route_info.update(
            {
                "router_type": r_type,
                "used_pass2": bool(use_p2),
                "route_prob": round(float(prob), 4),
                "router_us": round(router_us, 1),
            }
        )

        if use_p2:
            hydrate_pass2_cache(model, caches)
            if ids_np.size > chunk_size:
                route_info["long_ctx_t2_catchup"] = True
                close_loop_cache(tail_snap)
                close_loop_cache(caches)
                new_caches = model.make_cache()
                caches[:] = new_caches
                hydrate_pass2_cache(model, caches)
                last_logits, _ = prefill_loop_hkv(
                    model, ids_np, caches, chunk_size=chunk_size, use_pass2=True
                )
            else:
                old_tail = caches[ce:n_base]
                for j, c_s in enumerate(tail_snap):
                    caches[ce + j] = c_s
                close_loop_cache(old_tail)
                last_logits = model.forward_pass2_and_tail(
                    last_tok,
                    p1_exit,
                    caches[:n_base],
                    caches[n_base:],
                    mask,
                    conv_mask,
                    use_pass2=True,
                )[0, -1, :]
                mx.eval(last_logits)
        else:
            close_loop_cache(tail_snap)
            last_logits = t1_logits

        dt = time.perf_counter() - t0
        pf_stats = {
            "tokens": int(ids_np.size),
            "use_pass2": bool(use_p2),
            "elapsed_s": round(dt, 3),
            "prefill_tok_s": round(int(ids_np.size) / max(dt, 1e-6), 2),
            **loop_cache_stats(caches, n_base=n_base),
        }

    gen_ids, dec_stats = decode_loop_hkv(
        model,
        last_logits,
        caches,
        max_tokens=max_tokens,
        temperature=temperature,
        use_pass2=route_info["used_pass2"],
        eos_ids=eos_ids,
    )
    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if tokenizer is not None else ""
    final_stats = {
        "routing": route_info,
        "prefill": pf_stats,
        "decode": dec_stats,
        "cache": loop_cache_stats(caches, n_base=model.n_base_layers),
    }
    return text, gen_ids, final_stats
