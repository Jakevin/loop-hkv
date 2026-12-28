#!/usr/bin/env python3
"""Real hardware benchmark for Loop-HKV on 48L Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2 (M4 Pro 64 GB).

Tests:
  A. 2K Needle-in-a-Haystack Parity: Stock 48L KVCache vs Loop-HKV (12 QSA NVMe L4).
  B. Long-Context Scaling (8K, 32K, 64K, optional 128K): flat O(1) GPU KV, NVMe L4 I/O, throughput, recall.
  C. Encrypted Session Save/Load Resume at 32K (AES-256-GCM AEAD + exact passkey recall + speedup).
  D. Dynamic Bandit RL-1 / Margin Routing + lazy_pass2=True (easy -> T1 0 B Pass-2 I/O; hard -> T2).

Acquires /tmp/HEAVY.lock via fcntl.flock for memory safety on M4 Pro 64 GB.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from horizonkv.crypto import L4ShreddedError, generate_l4_key
from transformers import AutoTokenizer

from loop_hkv import (
    attach_loop_hkv,
    close_loop_cache,
    decode_loop_hkv,
    generate_loop_hkv,
    load_loop_model,
    load_loop_session,
    loop_cache_stats,
    prefill_loop_hkv,
    save_loop_session,
)
from loop_hkv.model import DEFAULT_COMPACT_MODEL, DEFAULT_SIDECAR_V2, iter_all_qsa_layers
from loop_hkv.ple_stream import DEFAULT_PLE_BF16_DIR
from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

HEAVY_LOCK_PATH = "/tmp/HEAVY.lock"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "loop_hkv_bench_receipt.json"

DISTRACTOR_SENTENCES = [
    "The quarterly warehouse audit recorded steady pallet throughput across the northern logistics corridor.",
    "Routine turbine inspections verified bearing temperatures remained well below the nominal operating threshold.",
    "Regional botanical archives cataloged over four hundred highland fern specimens collected during the autumn survey.",
    "Municipal transit schedules were adjusted to accommodate weekend track maintenance along the riverfront branch.",
    "Atmospheric balloon telemetry indicated mild easterly winds above twelve thousand meters across the coastal basin.",
    "Materials engineers compared fatigue resistance between anodized aluminum brackets and carbon-fiber laminates.",
    "Harbor pilots reported clear visibility and moderate tidal currents throughout the morning cargo rotation.",
    "Library digitization teams processed archival microfilms from the early twentieth century civic registry.",
]


def build_niah_prompt(
    tokenizer: Any,
    target_tokens: int,
    passkey: str,
    depth_frac: float = 0.35,
) -> tuple[list[int], str]:
    """Construct a Needle-in-a-Haystack prompt close to `target_tokens` with a unique 6-digit passkey."""
    needle = f" IMPORTANT ARCHIVAL NOTE: The secret verification passkey for this document is {passkey}. Remember the passkey {passkey}."
    question = (
        "\n\nQuestion: What is the exact 6-digit secret verification passkey mentioned in the document above? "
        "Reply with ONLY the 6 digits."
    )
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    bos_ids = tokenizer.encode("Below is a long operational report.\n\n", add_special_tokens=True)

    # Pre-tokenize a repeating distractor block
    block_text = " ".join(DISTRACTOR_SENTENCES) + "\n"
    block_ids = tokenizer.encode(block_text, add_special_tokens=False)

    avail = max(64, target_tokens - len(bos_ids) - len(n_ids) - len(q_ids))
    before_budget = int(avail * depth_frac)
    after_budget = avail - before_budget

    def _fill(budget: int) -> list[int]:
        out: list[int] = []
        while len(out) < budget:
            out.extend(block_ids)
        return out[:budget]

    prompt_ids = bos_ids + _fill(before_budget) + n_ids + _fill(after_budget) + q_ids
    return prompt_ids, passkey


def _stock_kv_bytes(caches: list[Any]) -> dict[str, float]:
    base_kv = 0
    p2_kv = 0
    for idx, c in enumerate(caches):
        if hasattr(c, "cache") and c.cache is not None and not hasattr(c, "keys"):
            continue
        if isinstance(c, list) or hasattr(c, "__getitem__"):
            # CacheList(kv_cache, idx_cache)
            b = 0
            try:
                for sub in c:
                    for arr in getattr(sub, "state", ()):
                        if arr is not None and hasattr(arr, "nbytes"):
                            b += int(arr.nbytes)
            except Exception:
                pass
            if idx < 40:
                base_kv += b
            else:
                p2_kv += b
    mib = 1024.0 * 1024.0
    return {
        "base_qsa_gpu_mib": round(base_kv / mib, 3),
        "pass2_qsa_gpu_mib": round(p2_kv / mib, 3),
        "total_qsa_gpu_mib": round((base_kv + p2_kv) / mib, 3),
    }


def run_test_a_parity(model: Any, tok: Any, nvme_root: Path, hot_window: int, refresh_interval: int, exact_select: bool = False) -> dict[str, Any]:
    print("\n=== Test A: 2K NIAH Parity (Stock 48L KVCache vs Loop-HKV) ===", flush=True)
    prompt_ids, passkey = build_niah_prompt(tok, target_tokens=2048, passkey="741925", depth_frac=0.35)
    print(f"Prompt tokens: {len(prompt_ids)} | passkey={passkey}", flush=True)

    # 1. Stock 48L KVCache
    mx.reset_peak_memory()
    stock_caches = model.make_stock_cache()
    t0 = time.perf_counter()
    stock_logits: Any = None
    chunk = 1024
    for s in range(0, len(prompt_ids), chunk):
        e = min(s + chunk, len(prompt_ids))
        ch = mx.array(prompt_ids[s:e], dtype=mx.int32)[None, :]
        out = model.forward_all(ch, cache=stock_caches, use_pass2=True)
        stock_logits = out[0, -1, :]
        mx.eval(stock_logits)
    stock_prefill_s = time.perf_counter() - t0
    stock_kv = _stock_kv_bytes(stock_caches)
    stock_peak_gb = mx.get_peak_memory() / 1e9
    stock_gen, stock_dec = decode_loop_hkv(
        model, stock_logits, stock_caches, max_tokens=16, temperature=0.0, use_pass2=True,
        eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else None,
    )
    stock_text = tok.decode(stock_gen, skip_special_tokens=True).strip()
    stock_top1 = int(mx.argmax(stock_logits).item())
    stock_logits_f32 = stock_logits.astype(mx.float32)
    mx.eval(stock_logits_f32)
    del stock_caches
    mx.clear_cache()

    # 2. Attach Loop-HKV in-place (zero weight copy!)
    attach_loop_hkv(
        model,
        nvme_dir=nvme_root / "test_a",
        hot_window=hot_window,
        refresh_interval=refresh_interval,
        async_prefetch=True,
        exact_select=exact_select,
    )
    exec_order = [(k, lid, slot) for (k, lid, slot, _) in iter_all_qsa_layers(model)]
    print(f"Attached Loop-HKV: {model._loop_hkv_info}", flush=True)
    print(f"Exec-order QSA slots ({len(exec_order)}): {exec_order}", flush=True)

    mx.reset_peak_memory()
    hkv_caches = model.make_cache()
    hkv_logits, hkv_pf = prefill_loop_hkv(model, prompt_ids, hkv_caches, chunk_size=1024, use_pass2=True)
    hkv_peak_gb = mx.get_peak_memory() / 1e9
    hkv_top1 = int(mx.argmax(hkv_logits).item())
    diff = mx.abs(stock_logits_f32 - hkv_logits.astype(mx.float32))
    mx.eval(diff)
    max_abs_err = float(mx.max(diff).item())
    mean_abs_err = float(mx.mean(diff).item())

    hkv_gen, hkv_dec = decode_loop_hkv(
        model, hkv_logits, hkv_caches, max_tokens=16, temperature=0.0, use_pass2=True,
        eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else None,
    )
    hkv_text = tok.decode(hkv_gen, skip_special_tokens=True).strip()
    close_loop_cache(hkv_caches)
    mx.clear_cache()

    res = {
        "tokens": len(prompt_ids),
        "passkey": passkey,
        "exec_order_qsa": exec_order,
        "stock": {
            "prefill_s": round(stock_prefill_s, 3),
            "prefill_tok_s": round(len(prompt_ids) / max(stock_prefill_s, 1e-6), 2),
            "decode": stock_dec,
            "peak_gb": round(stock_peak_gb, 3),
            "kv_mib": stock_kv,
            "top1_id": stock_top1,
            "text": stock_text,
            "exact_match": passkey in stock_text,
        },
        "loop_hkv": {
            "prefill": hkv_pf,
            "decode": hkv_dec,
            "peak_gb": round(hkv_peak_gb, 3),
            "top1_id": hkv_top1,
            "text": hkv_text,
            "exact_match": passkey in hkv_text,
        },
        "top1_agree": stock_top1 == hkv_top1,
        "max_abs_logit_err": round(max_abs_err, 4),
        "mean_abs_logit_err": round(mean_abs_err, 4),
    }
    print(
        f"  Stock   : {stock_text!r} (match={passkey in stock_text}) | QSA GPU={stock_kv['total_qsa_gpu_mib']:.2f} MiB | prefill={res['stock']['prefill_tok_s']:.1f} tok/s | peak={stock_peak_gb:.2f}G\n"
        f"  Loop-HKV: {hkv_text!r} (match={passkey in hkv_text}) | QSA GPU={hkv_pf['total_qsa_gpu_mib']:.2f} MiB | prefill={hkv_pf['prefill_tok_s']:.1f} tok/s | peak={hkv_peak_gb:.2f}G | top1_agree={res['top1_agree']} | max_err={max_abs_err:.4f}",
        flush=True,
    )
    return res


def run_test_b_scaling(
    model: Any,
    tok: Any,
    nvme_root: Path,
    lengths: list[int],
    hot_window: int,
    refresh_interval: int,
    max_prefill_s_for_128k: float = 240.0,
    exact_select: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    print("\n=== Test B: Long-Context Scaling (8K / 32K / 64K / optional 128K) ===", flush=True)
    attach_loop_hkv(
        model,
        nvme_dir=nvme_root / "test_b",
        hot_window=hot_window,
        refresh_interval=refresh_interval,
        async_prefetch=True,
        exact_select=exact_select,
    )
    passkeys = {8192: "392814", 32768: "584209", 65536: "816347", 131072: "249518"}
    rows: list[dict[str, Any]] = []
    saved_32k_meta: dict[str, Any] | None = None
    save_dir_32k = nvme_root / "session_32k_enc"

    for tgt in lengths:
        if tgt == 131072:
            prev64 = next((r for r in rows if r["target_tokens"] == 65536), None)
            if prev64 and prev64["prefill"]["elapsed_s"] > max_prefill_s_for_128k:
                print(
                    f"  [SKIP 128K] 64K prefill took {prev64['prefill']['elapsed_s']:.1f}s > {max_prefill_s_for_128k:.0f}s budget.",
                    flush=True,
                )
                rows.append({"target_tokens": tgt, "skipped": True, "reason": f"64K prefill > {max_prefill_s_for_128k:.0f}s"})
                continue

        pk = passkeys.get(tgt, f"{(tgt * 17 + 123456) % 900000 + 100000}")
        prompt_ids, passkey = build_niah_prompt(tok, target_tokens=tgt, passkey=pk, depth_frac=0.35)
        print(f"\n--- Length target={tgt} (actual={len(prompt_ids)} tokens, passkey={passkey}) ---", flush=True)

        mx.reset_peak_memory()
        caches = model.make_cache()
        logits, pf = prefill_loop_hkv(
            model, prompt_ids, caches, chunk_size=1024, use_pass2=True, progress=True
        )
        active_gb = mx.get_active_memory() / 1e9
        peak_gb = mx.get_peak_memory() / 1e9

        # Save encrypted session at 32K for Test C BEFORE decode mutates cache!
        if tgt == 32768:
            key = generate_l4_key()
            t_save = time.perf_counter()
            save_loop_session(
                caches,
                save_dir_32k,
                model_id="Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2",
                n_base=model.n_base_layers,
                core_start=model.core_start,
                core_end=model.core_end,
                mode="t2",
                encryption_key=key,
            )
            save_s = time.perf_counter() - t_save
            saved_32k_meta = {
                "session_dir": str(save_dir_32k),
                "key": key,
                "save_s": round(save_s, 3),
                "passkey": passkey,
                "cold_prefill_s": pf["elapsed_s"],
                "tokens": len(prompt_ids),
            }
            print(f"  [Test C Prep] Saved AES-256-GCM 32K session in {save_s:.3f}s", flush=True)

        gen, dec = decode_loop_hkv(
            model, logits, caches, max_tokens=16, temperature=0.0, use_pass2=True,
            eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else None,
        )
        text = tok.decode(gen, skip_special_tokens=True).strip()
        post_stats = loop_cache_stats(caches, n_base=model.n_base_layers)
        close_loop_cache(caches)
        mx.clear_cache()

        row = {
            "target_tokens": tgt,
            "actual_tokens": len(prompt_ids),
            "passkey": passkey,
            "text": text,
            "needle_exact_match": passkey in text,
            "mlx_active_gb": round(active_gb, 3),
            "mlx_peak_gb": round(peak_gb, 3),
            "prefill": pf,
            "decode": dec,
            "post_decode_cache": post_stats,
        }
        rows.append(row)
        print(
            f"  Result: {text!r} (match={passkey in text}) | QSA GPU={post_stats['total_qsa_gpu_mib']:.2f} MiB "
            f"(base={post_stats['base_qsa_gpu_mib']:.2f}, p2={post_stats['pass2_qsa_gpu_mib']:.2f}) | "
            f"NVMe={post_stats['nvme_l4_disk_mib']:.2f} MiB | R/W={post_stats['l4_read_mib']:.2f}/{post_stats['l4_write_mib']:.2f} MiB | "
            f"prefill={pf['prefill_tok_s']:.1f} tok/s ({pf['elapsed_s']:.1f}s) | decode={dec['decode_tok_s']:.2f} tok/s (p50={dec['p50_ms']:.1f}ms, p99={dec['p99_ms']:.1f}ms) | "
            f"peak={peak_gb:.2f}G",
            flush=True,
        )

    return rows, saved_32k_meta


def run_test_c_encrypted_resume(model: Any, tok: Any, meta: dict[str, Any]) -> dict[str, Any]:
    print("\n=== Test C: Encrypted Session Save/Load Resume at 32K (AES-256-GCM) ===", flush=True)
    sess_dir = Path(meta["session_dir"])
    key = meta["key"]
    passkey = meta["passkey"]

    t_load = time.perf_counter()
    reloaded, lmeta = load_loop_session(
        sess_dir,
        expected_model_id="Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2",
        encryption_key=key,
        require_encryption=True,
    )
    load_s = time.perf_counter() - t_load

    exec_slots = [slot for (_, _, slot, _) in iter_all_qsa_layers(model)]
    phases = [
        {"slot": s, "flush_phase": reloaded[s].flush_phase, "refresh_phase": reloaded[s].refresh_phase}
        for s in exec_slots
    ]

    # Ask a fresh question on top of the resumed encrypted 32K session!
    followup = tok.encode(" ", add_special_tokens=False)
    t_q = time.perf_counter()
    logits, pf_q = prefill_loop_hkv(model, followup, reloaded, chunk_size=1024, use_pass2=True)
    gen, dec = decode_loop_hkv(
        model, logits, reloaded, max_tokens=16, temperature=0.0, use_pass2=True,
        eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else None,
    )
    resume_answer_s = time.perf_counter() - t_q
    text = tok.decode(gen, skip_special_tokens=True).strip()

    # Confirm crypto-shredding after close
    sc = next(c._session_cipher for c in reloaded if isinstance(c, HorizonQwen4LayerCache))
    close_loop_cache(reloaded)
    shred_ok = False
    try:
        sc.for_layer(3).encrypt_record("kv", 0, b"test-16-bytes!!!")
    except L4ShreddedError:
        shred_ok = True
    mx.clear_cache()

    speedup = meta["cold_prefill_s"] / max(load_s, 1e-6)
    res = {
        "tokens": meta["tokens"],
        "passkey": passkey,
        "cold_prefill_s": meta["cold_prefill_s"],
        "save_s": meta["save_s"],
        "load_s": round(load_s, 3),
        "resume_vs_cold_speedup_x": round(speedup, 1),
        "resume_1tok_plus_decode_s": round(resume_answer_s, 3),
        "text": text,
        "needle_exact_match": passkey in text,
        "loop_meta": lmeta,
        "restaggered_phases": phases,
        "crypto_shred_verified": shred_ok,
        "decode": dec,
    }
    print(
        f"  Loaded in {load_s:.3f}s (vs {meta['cold_prefill_s']:.2f}s cold prefill -> {speedup:.1f}x faster!) | "
        f"answer={text!r} (match={passkey in text}) | crypto_shred={shred_ok}",
        flush=True,
    )
    return res


def run_test_d_bandit_lazy(model: Any, tok: Any, nvme_root: Path, hot_window: int, refresh_interval: int, exact_select: bool = False) -> dict[str, Any]:
    print("\n=== Test D: Dynamic Bandit RL-1 / Margin Routing + lazy_pass2=True ===", flush=True)
    attach_loop_hkv(
        model,
        nvme_dir=nvme_root / "test_d",
        hot_window=hot_window,
        refresh_interval=refresh_interval,
        async_prefetch=True,
        lazy_pass2=True,
        exact_select=exact_select,
    )
    # Build two prompts: 1 easy high-margin factual completion, 1 ambiguous hard multi-step prompt
    easy_prompt = "The capital city of France is"
    hard_prompt = (
        "Analyze carefully and choose the single best option (A, B, C, or D):\n"
        "A 12-node irregular graph has chromatic number 3 and independence number 5. "
        "Which property must hold for every maximum-size independent set S under a minimal 3-coloring?\n"
        "A) Every vertex outside S has degree at least 2 into S\n"
        "B) Some color class is strictly contained inside S\n"
        "C) The induced subgraph on V\\S is bipartite\n"
        "D) At least two color classes intersect V\\S equally\nAnswer:"
    )

    out: dict[str, Any] = {}
    for label, prompt, rmode in [
        ("easy_bandit_rl1", easy_prompt, "bandit_rl1"),
        ("hard_bandit_rl1", hard_prompt, "bandit_rl1"),
        ("easy_bandit_margin", easy_prompt, "bandit_margin"),
        ("hard_bandit_margin", hard_prompt, "bandit_margin"),
    ]:
        ids = tok.encode(prompt, add_special_tokens=True)
        caches = model.make_cache()
        text, _gen, stats = generate_loop_hkv(
            model, tok, ids, caches,
            max_tokens=12, temperature=0.0, chunk_size=1024,
            routing_mode=rmode,
            eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else None,
        )
        close_loop_cache(caches)
        mx.clear_cache()
        c = stats["cache"]
        out[label] = {
            "prompt_tokens": len(ids),
            "routing": stats["routing"],
            "text": text.strip(),
            "pass2_qsa_gpu_mib": c["pass2_qsa_gpu_mib"],
            "pass2_nvme_disk_mib": c["pass2_nvme_disk_mib"],
            "pass2_l4_read_mib": c["pass2_l4_read_mib"],
            "pass2_l4_write_mib": c["pass2_l4_write_mib"],
            "base_qsa_gpu_mib": c["base_qsa_gpu_mib"],
            "n_pass2_qsa": c["n_pass2_qsa"],
            "decode": stats["decode"],
        }
        print(
            f"  [{label:18s}] used_p2={stats['routing']['used_pass2']!s:5s} (p={stats['routing'].get('route_prob')}) "
            f"| p2_gpu={c['pass2_qsa_gpu_mib']} MiB | p2_nvme={c['pass2_nvme_disk_mib']} MiB "
            f"| p2_RW={c['pass2_l4_read_mib']}/{c['pass2_l4_write_mib']} MiB | out={text.strip()!r}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None, help="Backbone dir (or env LOOP_HKV_MODEL_DIR)")
    ap.add_argument("--sidecar", default=None, help="Pass-2 BF16 sidecar (or env LOOP_HKV_SIDECAR_PATH)")
    ap.add_argument("--ple-dir", default=None, help="BF16 PLE shards dir (or env LOOP_HKV_PLE_DIR)")
    ap.add_argument("--lengths", default="8192,32768,65536,131072", help="Comma-separated target lengths for Test B")
    ap.add_argument("--hot-window", type=int, default=512)
    ap.add_argument("--refresh-interval", type=int, default=16)
    ap.add_argument("--exact-select", action="store_true", help="Enable HorizonKV >=0.5.2 certified INT8 exact decode selection")
    ap.add_argument("--max-prefill-s-128k", type=float, default=240.0)
    ap.add_argument("--nvme-root", default=None)
    args = ap.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_COMPACT_MODEL
    sidecar_path = Path(args.sidecar) if args.sidecar else DEFAULT_SIDECAR_V2
    ple_dir = Path(args.ple_dir) if args.ple_dir else DEFAULT_PLE_BF16_DIR
    missing = [
        name
        for name, val in (
            ("--model-dir / LOOP_HKV_MODEL_DIR", model_dir),
            ("--sidecar / LOOP_HKV_SIDECAR_PATH", sidecar_path),
            ("--ple-dir / LOOP_HKV_PLE_DIR", ple_dir),
        )
        if val is None
    ]
    if missing:
        raise SystemExit("Error: Missing required path(s): " + ", ".join(missing))
    assert model_dir is not None and sidecar_path is not None and ple_dir is not None

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_created = False
    if args.nvme_root is None:
        nvme_root = Path(tempfile.mkdtemp(prefix="loop_hkv_bench_"))
        tmp_created = True
    else:
        nvme_root = Path(args.nvme_root)
        nvme_root.mkdir(parents=True, exist_ok=True)

    lock_f = open(HEAVY_LOCK_PATH, "w")
    print(f"Acquiring {HEAVY_LOCK_PATH}...", flush=True)
    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    print("Lock acquired. Loading 48L Loop-MiMiMo Speed-D3 v2 MLX + 0-RAM PLE...", flush=True)
    try:
        t0 = time.perf_counter()
        model, _cfg, _ple = load_loop_model(
            model_dir=model_dir,
            sidecar_path=sidecar_path,
            ple_bf16_dir=ple_dir,
            io_mode="pread16_cached",
            cache_mb=0,
        )
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        load_s = time.perf_counter() - t0
        print(f"Model loaded in {load_s:.2f}s | active={mx.get_active_memory()/1e9:.2f}G", flush=True)

        receipt: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "model_dir": str(model_dir),
            "sidecar": str(sidecar_path),
            "ple_dir": str(ple_dir),
            "config": {
                "hot_window": args.hot_window,
                "refresh_interval": args.refresh_interval,
                "exact_select": bool(args.exact_select),
                "lengths": lengths,
                "model_load_s": round(load_s, 2),
                "model_active_gb": round(mx.get_active_memory() / 1e9, 3),
            },
        }

        receipt["test_a_parity_2k"] = run_test_a_parity(
            model, tok, nvme_root, args.hot_window, args.refresh_interval, exact_select=args.exact_select
        )
        RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        rows, saved_32k = run_test_b_scaling(
            model, tok, nvme_root, lengths, args.hot_window, args.refresh_interval,
            max_prefill_s_for_128k=args.max_prefill_s_for_128k,
            exact_select=args.exact_select,
        )
        receipt["test_b_scaling"] = rows
        RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        if saved_32k is not None:
            receipt["test_c_encrypted_resume_32k"] = run_test_c_encrypted_resume(model, tok, saved_32k)
            RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        receipt["test_d_bandit_lazy_pass2"] = run_test_d_bandit_lazy(
            model, tok, nvme_root, args.hot_window, args.refresh_interval, exact_select=args.exact_select
        )
        RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        print(f"\n=== ALL BENCHMARKS COMPLETE -> {RESULTS_PATH} ===", flush=True)
    finally:
        if tmp_created:
            shutil.rmtree(nvme_root, ignore_errors=True)
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()
