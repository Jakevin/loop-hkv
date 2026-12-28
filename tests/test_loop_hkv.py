"""Unit & integration tests for Loop-HKV on a tiny synthetic Qwen4+Pass-2 model.

Covers:
  1. Unified execution-order staggered phasing + stock KVCache vs Loop-HKV parity.
  2. Plaintext AND AES-256-GCM encrypted save/load round-trip (bit-identical logits + crypto-shredding).
  3. Lazy Pass-2 allocation + T1-only mode guarantees 0 B Pass-2 GPU KV and 0 B Pass-2 NVMe I/O.
  4. Zero-Probe 24D L23 routing (T1 0 B Pass-2, T2 single-tail zero-double-compute).
  5. `bandit_mc` 4-way candidate_ids enforcement + execution.
  6. Long-context multi-chunk T2 catch-up path.
  7. Pass-2 / Base QSA offset mismatch guard.
  8. Fail-closed `lazy_pass2=True` + `encrypt_l4=True` guard + CLI safe flag helper.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from horizonkv.crypto import L4ShreddedError, generate_l4_key
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import Attention
from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

from loop_hkv import (
    LoopMiMiMoModel,
    attach_loop_hkv,
    close_loop_cache,
    generate_loop_hkv,
    iter_all_qsa_layers,
    load_loop_session,
    prefill_loop_hkv,
    save_loop_session,
)
from loop_hkv.cli import resolve_cli_lazy_pass2


class _DummyTextArgs:
    def __init__(self):
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 16
        self.indexer_head_dim = 16
        self.indexer_compress_ratio = 4
        self.indexer_n_heads = 2
        self.indexer_kv_heads = 1
        self.indexer_budget = 64
        self.sparse_attention = True
        self.sparse_prefill_min_context = 0
        self.sparse_prefill_fused = False
        self.rms_norm_eps = 1e-6
        self.rope_theta = 10000.0
        self.rope_scaling = None
        self.partial_rotary_factor = 1.0
        self.tie_word_embeddings = True
        self.max_position_embeddings = 8192
        self.layer_types = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
        self.num_experts = 8
        self.num_experts_per_tok = 2
        self.shared_expert_intermediate_size = 32
        self.hc_count = 1
        self.attention_bias = False
        self.attention_dropout = 0.0
        self.linear_conv_kernel_dim = 4
        self.linear_key_head_dim = 16
        self.linear_num_key_heads = 2
        self.linear_num_value_heads = 2
        self.linear_value_head_dim = 16
        self.rope_parameters = {"rope_theta": 10000.0, "partial_rotary_factor": 1.0}


class _DummyMLP(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)


class _DummyHC(nn.Module):
    def __call__(self, h: mx.array):
        return h, None


class _SynthQSALayer(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.layer_type = "full_attention"
        self.self_attn = Attention(args)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp_hyper_connection = _DummyHC()
        self.mlp = _DummyMLP(args)
        self.ple = None

    def __call__(self, h, mask=None, conv_mask=None, cache=None, ids=None):
        return h + self.self_attn(self.norm(h), mask, cache)


class _SynthPass2QSA(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.layer_type = "full_attention"
        self.self_attn = Attention(args)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, base_layer, h, *, mask=None, conv_mask=None, cache=None):
        return h + self.self_attn(self.norm(h), mask, cache)


class _SynthLinLayer(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.layer_type = "linear_attention"
        self.proj = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp_hyper_connection = _DummyHC()
        self.mlp = _DummyMLP(args)
        self.ple = None

    def __call__(self, h, mask=None, conv_mask=None, cache=None, ids=None):
        y = self.proj(self.norm(h))
        if cache is not None and hasattr(cache, "cache"):
            prev = cache.cache[0]
            s = prev + mx.sum(y, axis=1, keepdims=True) if prev is not None else mx.sum(y, axis=1, keepdims=True)
            cache.cache[0] = s
        return h + 0.1 * y


class _SynthPass2Lin(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.layer_type = "linear_attention"
        self.proj = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, base_layer, h, *, mask=None, conv_mask=None, cache=None):
        y = self.proj(self.norm(h))
        if cache is not None and hasattr(cache, "cache"):
            prev = cache.cache[0]
            s = prev + mx.sum(y, axis=1, keepdims=True) if prev is not None else mx.sum(y, axis=1, keepdims=True)
            cache.cache[0] = s
        return h + 0.1 * y


class _SynthInner(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(128, args.hidden_size)
        self.layers = [
            _SynthLinLayer(args),
            _SynthQSALayer(args),  # slot 1 (base QSA #1)
            _SynthLinLayer(args),
            _SynthQSALayer(args),  # slot 3 (base QSA #2)
        ]
        self.hc = 1
        self.first_attention = 1
        self.first_linear = 0
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def hyper_connection_mixer(self, h):
        return self.norm(h)


class _SynthBase(nn.Module):
    def __init__(self, args: _DummyTextArgs):
        super().__init__()
        self.args = SimpleNamespace(text=args)
        self.model = _SynthInner(args)

    def make_cache(self):
        return [
            ArraysCache(2),
            CacheList(KVCache(), KVCache()),
            ArraysCache(2),
            CacheList(KVCache(), KVCache()),
        ]


def _make_synth_model() -> LoopMiMiMoModel:
    mx.random.seed(7)
    args = _DummyTextArgs()
    base = _SynthBase(args)
    p2 = [_SynthPass2Lin(args), _SynthPass2QSA(args)]
    m = LoopMiMiMoModel(base, core_start=0, core_end=2, pass2_layers=p2, fixed_gate_one=True)
    mx.eval(m.parameters())
    return m


# Make generate_loop_hkv accept our stub via isinstance check by subclassing ZeroProbe24DRouter
from loop_hkv.router import ZeroProbe24DRouter  # noqa: E402


class _FakeZP(ZeroProbe24DRouter):
    def __init__(self, decision: bool, prob: float):
        self.lam = "0.02"
        self._decision = decision
        self._prob = prob
        self.calls = 0

    def should_loop(self, hidden_p1_mean, router_ents, threshold=0.5):
        self.calls += 1
        assert len(hidden_p1_mean) == 64
        assert len(router_ents) == 2
        return self._decision, self._prob


def test_execution_order_phasing_and_stock_parity():
    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_parity_"))
    try:
        model = _make_synth_model()
        seq = [int(i % 100) + 1 for i in range(600)]

        stock_cache = model.make_stock_cache()
        stock_logits = model.forward_all(mx.array([seq], dtype=mx.int32), cache=stock_cache, use_pass2=True)[0, -1, :]
        mx.eval(stock_logits)

        attach_loop_hkv(model, nvme_dir=tmp, hot_window=128, refresh_interval=12, async_prefetch=True)
        info = model._loop_hkv_info
        assert info["patched_base_qsa"] == 2
        assert info["patched_pass2_qsa"] == 1
        assert info["patched_total_qsa"] == 3

        exec_slots = [slot for (_, _, slot, _) in iter_all_qsa_layers(model)]
        assert exec_slots == [1, 5, 3]

        caches = model.make_cache()
        assert [caches[s].flush_phase for s in exec_slots] == [0, 1, 2]
        assert [caches[s].refresh_phase for s in exec_slots] == [0, 4, 8]

        hkv_logits, st = prefill_loop_hkv(model, seq, caches, chunk_size=128, use_pass2=True)
        assert st["n_base_qsa"] == 2
        assert st["n_pass2_qsa"] == 1
        assert st["offset"] == len(seq)
        assert st["base_nvme_disk_mib"] > 0.0
        assert st["pass2_nvme_disk_mib"] > 0.0

        diff = mx.abs(stock_logits.astype(mx.float32) - hkv_logits.astype(mx.float32))
        max_err = float(mx.max(diff).item())
        assert int(mx.argmax(stock_logits).item()) == int(mx.argmax(hkv_logits).item()), f"Top-1 mismatch (max_err={max_err})"
        assert max_err < 0.25, f"Unexpected int8 logit error: {max_err}"
        close_loop_cache(caches)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.parametrize("encrypted", [False, True])
def test_save_load_session_roundtrip(encrypted: bool):
    tmp = Path(tempfile.mkdtemp(prefix=f"test_lhkv_sess_{encrypted}_"))
    sess_dir = tmp / "session"
    try:
        model = _make_synth_model()
        key = generate_l4_key() if encrypted else None
        attach_loop_hkv(
            model,
            nvme_dir=tmp / "live",
            hot_window=64,
            refresh_interval=12,
            encrypt_l4=encrypted,
            encryption_key=key,
        )
        seq = [int((i * 7) % 110) + 1 for i in range(320)]
        caches = model.make_cache()
        prefill_loop_hkv(model, seq, caches, chunk_size=128, use_pass2=True)

        nxt_in = mx.array([[42]], dtype=mx.int32)
        save_loop_session(
            caches,
            sess_dir,
            model_id="synth-loop",
            n_base=model.n_base_layers,
            core_start=model.core_start,
            core_end=model.core_end,
            encryption_key=key,
        )
        ref_logits = model.forward_all(nxt_in, cache=caches, use_pass2=True)[0, -1, :]
        mx.eval(ref_logits)
        close_loop_cache(caches)

        reloaded, lmeta = load_loop_session(
            sess_dir,
            expected_model_id="synth-loop",
            encryption_key=key,
            require_encryption=encrypted,
        )
        assert lmeta["pass2_saved"] is True
        assert [reloaded[s].flush_phase for s in (1, 5, 3)] == [0, 1, 2]
        assert [reloaded[s].refresh_phase for s in (1, 5, 3)] == [0, 4, 8]

        got_logits = model.forward_all(nxt_in, cache=reloaded, use_pass2=True)[0, -1, :]
        mx.eval(got_logits)
        max_diff = float(mx.max(mx.abs(ref_logits.astype(mx.float32) - got_logits.astype(mx.float32))).item())
        assert max_diff == 0.0, f"Reloaded logits differed by {max_diff}"

        if encrypted:
            sc = next(c._session_cipher for c in reloaded if isinstance(c, HorizonQwen4LayerCache))
            close_loop_cache(reloaded)
            with pytest.raises(L4ShreddedError):
                sc.for_layer(1).encrypt_record("kv", 0, b"x" * 16)
        else:
            close_loop_cache(reloaded)

        # Verify upstream HorizonKV >=0.8.0 rescales refresh_phase by preserved execution rank (flush_phase)
        rescaled, _ = load_loop_session(
            sess_dir,
            refresh_interval=24,
            expected_model_id="synth-loop",
            encryption_key=key,
            require_encryption=encrypted,
        )
        assert [rescaled[s].flush_phase for s in (1, 5, 3)] == [0, 1, 2]
        assert [rescaled[s].refresh_phase for s in (1, 5, 3)] == [0, 8, 16]
        close_loop_cache(rescaled)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lazy_pass2_t1_zero_io():
    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_lazy_"))
    try:
        model = _make_synth_model()
        attach_loop_hkv(model, nvme_dir=tmp, hot_window=64, refresh_interval=12, lazy_pass2=True)
        caches = model.make_cache()
        assert all(c is None for c in caches[model.n_base_layers :])

        seq = [int(i % 90) + 1 for i in range(300)]
        _logits, st = prefill_loop_hkv(model, seq, caches, chunk_size=128, use_pass2=False)
        assert st["n_pass2_qsa"] == 0
        assert st["pass2_qsa_gpu_mib"] == 0.0
        assert st["pass2_nvme_disk_mib"] == 0.0
        assert st["pass2_l4_read_mib"] == 0.0
        assert st["pass2_l4_write_mib"] == 0.0
        assert st["base_nvme_disk_mib"] > 0.0
        close_loop_cache(caches)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.parametrize("decision", [False, True])
def test_generate_zero_probe_single_and_multichunk(decision: bool):
    tmp = Path(tempfile.mkdtemp(prefix=f"test_lhkv_zp_{decision}_"))
    try:
        model = _make_synth_model()
        attach_loop_hkv(model, nvme_dir=tmp, hot_window=64, refresh_interval=12, lazy_pass2=True)

        # Single-chunk path (len <= chunk_size)
        c1 = model.make_cache()
        r1 = _FakeZP(decision, 0.9 if decision else 0.1)
        _t, gen1, st1 = generate_loop_hkv(
            model, None, [int(i % 50) + 1 for i in range(40)], c1,
            max_tokens=4, chunk_size=128, routing_mode="bandit_rl1", router=r1,
        )
        assert r1.calls == 1
        assert len(gen1) == 4
        assert st1["routing"]["router_type"] == "zero_probe_24d"
        assert st1["routing"]["used_pass2"] is decision
        if not decision:
            assert st1["cache"]["n_pass2_qsa"] == 0
            assert st1["cache"]["pass2_nvme_disk_mib"] == 0.0
        else:
            assert st1["cache"]["n_pass2_qsa"] == 1
            assert st1["cache"]["offset"] == 43  # 40 prefill + 3 decode forward steps
        close_loop_cache(c1)

        # Multi-chunk path (len > chunk_size) -> tests long_ctx_t2_catchup when decision=True
        c2 = model.make_cache()
        r2 = _FakeZP(decision, 0.85 if decision else 0.15)
        _t, gen2, st2 = generate_loop_hkv(
            model, None, [int(i % 50) + 1 for i in range(200)], c2,
            max_tokens=3, chunk_size=64, routing_mode="bandit_rl1", router=r2,
        )
        assert r2.calls == 1
        assert len(gen2) == 3
        assert st2["routing"].get("long_ctx_t2_catchup", False) is decision
        if not decision:
            assert st2["cache"]["n_pass2_qsa"] == 0
        else:
            assert st2["cache"]["n_pass2_qsa"] == 1
            assert st2["cache"]["offset"] == 202
        close_loop_cache(c2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bandit_mc_requires_candidates_and_runs():
    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_mc_"))
    try:
        model = _make_synth_model()
        attach_loop_hkv(model, nvme_dir=tmp, hot_window=64, refresh_interval=12, lazy_pass2=True)
        c = model.make_cache()
        with pytest.raises(ValueError, match="candidate_ids"):
            generate_loop_hkv(model, None, [1, 2, 3, 4], c, routing_mode="bandit_mc")
        _t, gen, st = generate_loop_hkv(
            model, None, [1, 2, 3, 4, 5], c, max_tokens=2, chunk_size=128,
            routing_mode="bandit_mc", candidate_ids=[10, 11, 12, 13],
        )
        assert len(gen) == 2
        assert st["routing"]["router_type"] == "mc_4way_bandit"
        close_loop_cache(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_offset_mismatch_guard_raises():
    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_off_"))
    try:
        model = _make_synth_model()
        attach_loop_hkv(model, nvme_dir=tmp, hot_window=64, refresh_interval=12, lazy_pass2=True)
        c = model.make_cache()
        prefill_loop_hkv(model, [1, 2, 3, 4, 5, 6], c, chunk_size=128, use_pass2=False)
        with pytest.raises(ValueError, match="misaligned"):
            prefill_loop_hkv(model, [7, 8], c, chunk_size=128, use_pass2=True)
        close_loop_cache(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lazy_encrypt_fail_closed_and_cli_helper():
    model = _make_synth_model()
    with pytest.raises(ValueError, match="fail-closed"):
        attach_loop_hkv(model, nvme_dir="/tmp/unused_lhkv", encrypt_l4=True, lazy_pass2=True)
    assert resolve_cli_lazy_pass2("bandit_rl1", encrypt=False) is True
    assert resolve_cli_lazy_pass2("bandit_rl1", encrypt=True) is False
    assert resolve_cli_lazy_pass2("always_t2", encrypt=False) is False
    assert resolve_cli_lazy_pass2("always_t2", encrypt=True) is False


def test_exact_select_propagates_and_lazy_hydrates():
    from loop_hkv import hydrate_pass2_cache

    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_exact_"))
    try:
        model = _make_synth_model()
        attach_loop_hkv(
            model,
            nvme_dir=tmp,
            hot_window=64,
            refresh_interval=12,
            lazy_pass2=True,
            exact_select=True,
        )
        assert model._loop_hkv_info["exact_select"] is True
        caches = model.make_cache()
        assert caches[1].exact_select is True
        assert caches[3].exact_select is True
        assert caches[5] is None

        hydrate_pass2_cache(model, caches)
        assert caches[5] is not None
        assert caches[5].exact_select is True

        _logits, st = prefill_loop_hkv(model, [int(i % 80) + 1 for i in range(200)], caches, chunk_size=128, use_pass2=True)
        assert st["offset"] == 200
        close_loop_cache(caches)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_session_model_fingerprint_enforcement():
    tmp = Path(tempfile.mkdtemp(prefix="test_lhkv_fp_"))
    sess_dir = tmp / "session"
    try:
        model = _make_synth_model()
        attach_loop_hkv(model, nvme_dir=tmp / "live", hot_window=64, refresh_interval=12)
        caches = model.make_cache()
        prefill_loop_hkv(model, [int(i % 60) + 1 for i in range(160)], caches, chunk_size=128, use_pass2=True)
        save_loop_session(
            caches,
            sess_dir,
            model_id="synth-loop",
            n_base=model.n_base_layers,
            core_start=model.core_start,
            core_end=model.core_end,
            model_fingerprint="synth-std-v2",
        )
        close_loop_cache(caches)

        ok, _meta = load_loop_session(sess_dir, expected_model_fingerprint="synth-std-v2")
        close_loop_cache(ok)

        with pytest.raises(ValueError, match="fingerprint"):
            load_loop_session(sess_dir, expected_model_fingerprint="synth-unc-v2")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
