# Loop-HKV

**Loop-aware HorizonKV (NVMe L4 KV paging + AES-256-GCM session persistence + calibrated Zero-Probe 24D dynamic depth routing) for 48L `Qwen4-35B-A3B-loop-MiMiMo` (`Speed-D3 v2` + `0-RAM BF16 PLE streaming`) on Apple Silicon.**

Built directly on top of the MIT-licensed [`ashhart/HKV`](https://github.com/ashhart/HKV) (`horizonkv v0.8.0`, including our merged upstream PR [`ashhart/HKV#35`](https://github.com/ashhart/HKV/pull/35)) engine — reusing its QSA NVMe L4 paging, INT8 block quantization, opt-in `exact_select=True` certified decode top-k index (`v0.5.2`), prefetch-safe saves & generation GC (`v0.5.3`), `model_fingerprint` session verification (`v0.5.4`), native `flush_phase`/`refresh_phase` session preservation & `.state` property (`v0.8.0`), SHA-256 session manifests, AES-256-GCM AEAD encryption, and crypto-shredding with zero reinvented wheel.

---

## Architecture

```text
Prompt Tokens
   │
   ▼
[Embed + 0-RAM BF16 PLE (os.pread SSD streaming)]
   │
   ▼
Base Layers L0..L23  (18 GDN linear + 6 Base QSA: L3, L7, L11, L15, L19, L23)
   │                    └─ HKV flush_phase 0..5, refresh_phase 0..6
   │
   ├──► [Zero-Probe 24D Router at L23 Exit]  (~0.76 ms CPU, ZERO double-tail!)
   │       ├─ Easy (T1): run Tail L24..39 once  ──► 0.0 MiB Pass-2 GPU KV & NVMe I/O
   │       └─ Hard (T2): hydrate Pass-2 slots 40..47 on demand
   │          (single-chunk: direct Pass-2 + Tail once;
   │           multi-chunk: rebuilds aligned 48-slot T2 caches & re-prefills — see note below)
   ▼ (when T2 active)
Pass-2 Layers L16..L23 (slots 40..47: 6 GDN linear + 2 Pass-2 QSA: slot 43, slot 47)
   │                    └─ HKV flush_phase 6..7, refresh_phase 8..9
   │                       (shares ONLY frozen base routed experts)
   ▼
Base Tail L24..L39   (12 GDN linear + 4 Base QSA: L27, L31, L35, L39)
   │                    └─ HKV flush_phase 8..11, refresh_phase 10..14
   ▼
Hyper-Connection Mixer + Logits
```

### Routing Modes (`generate_loop_hkv`)

- **`bandit_rl1` (default open-ended)**: Uses **`ZeroProbe24DRouter`** strictly at **Pass-1 L23 exit** (16 PCA components of the 2048D Pass-1 exit 4-stream mean hidden state + 8D L16..23 top-8 MoE router entropies). Zero double-tail compute on single-chunk prompts!
  - *Important:* Calibrated on non-thinking chat prompts rendered with **`enable_thinking=False`**. Passing `enable_thinking=True` (`<think>\n`) shifts router entropy distributions and degrades calibration.
  - *Multi-chunk T2 catch-up cost:* When `len(prompt_ids) > chunk_size` and T2 fires, Loop-HKV closes the T1 cache, allocates an aligned 48-slot T2 cache, and re-prefills the prompt under T2 so Pass-2 QSA RoPE offsets stay exact (e.g., ~6 min at 128K).
- **`bandit_mc` (4-way multiple-choice only)**: Uses the MC-1070 calibrated `AdaptiveLoopBanditRouter` strictly over 4 candidate choice token IDs (`candidate_ids=[...]`, raises `ValueError` otherwise). Runs after Pass-1 tail (`L24..39`) and restores a tail snapshot when switching to T2.
- **`bandit_margin`**: Uncalibrated top-1/top-2 probability margin heuristic using `mx.topk(..., 16)` (not `mx.sort` over 248K vocab).
- **`always_t1` / `always_t2`**: Fixed 40L or 48L depth.

### Key Safety & Reliability Features (`v0.1.3`)

- **HorizonKV `v0.8.0` integration (upstream PR [#35](https://github.com/ashhart/HKV/pull/35) merged)**: Uses upstream native `HorizonQwen4LayerCache.state` and native `flush_phase`/`refresh_phase` preservation on session reload (removing downstream monkey-patching and post-reload phase restaggering), plus opt-in `exact_select=True` / `--exact-select`, `model_fingerprint` / `expected_model_fingerprint`, prefetch-safe saves, and reader-aware generation GC.
- **Unified 12-layer execution-order phasing**: Staggers `refresh_phase` and `flush_phase` across all **10 base + 2 Pass-2 = 12 QSA** layers in **TRUE forward execution order** (`base 3,7,11,15,19,23 → pass2 19(slot 43),23(slot 47) → base 27,31,35,39`) at attach time and after session reload.
- **Pass-2 / Base QSA offset mismatch guard**: `forward_pass2_and_tail` raises `ValueError` if Pass-2 cache offset disagrees with Base QSA cache offset (prevents silent RoPE corruption if T2 is invoked after T1 prefill without catch-up).
- **Fail-closed encryption & MLX-free CLI entrypoint**: `attach_loop_hkv(..., lazy_pass2=True, encrypt_l4=True)` raises `ValueError` so lazy Pass-2 slots can never hydrate unencrypted. In the CLI, `--encrypt` automatically disables `lazy_pass2` with a notice on stderr, cleans up temporary NVMe directories on exit, and defers MLX imports so `loop-hkv --help` and `loop-hkv info` work on Linux CI without MLX.
- **Known limitation**: `loop_meta.json` sits outside `ashhart/HKV`'s SHA-256 manifest/AEAD envelope (tampering can only reorder phase staggering, not alter KV contents).

---

## Quickstart

### Prerequisites & Install

`horizonkv` is **not** on PyPI — install it directly from the `third_party/HKV` git submodule. `mlx-lm` must include `mlx_lm.models.qwen4_exp` (e.g., `mlx-lm>=0.32.3.dev0` or upstream main).

```bash
git clone --recurse-submodules https://github.com/Jakevin/loop-hkv.git
cd loop-hkv
pip install --no-deps -e third_party/HKV
pip install cryptography transformers numpy
pip install --no-deps -e .
```

### Model Assets & Environment Variables

Loop-HKV does **not** hardcode local paths. Pass paths via CLI flags or environment variables:

- `LOOP_HKV_MODEL_DIR`: Speed-D3 v2 MLX backbone (`compact_model`) — download from [`Jakevin/Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2-16GB-MLX`](https://huggingface.co/Jakevin/Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2-16GB-MLX)
- `LOOP_HKV_SIDECAR_PATH`: BF16 Pass-2 sidecar (`mimimo_optB_mlx_bf16.safetensors` from the same HF repo)
- `LOOP_HKV_PLE_DIR`: Unquantized BF16 PLE shards (`Qwen4-35B-A3B-BF16-PLE` from the official Qwen4-35B-A3B BF16 release; only the `ngram_embedding` shards are streamed via `os.pread`)

```bash
export LOOP_HKV_MODEL_DIR=/path/to/Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2-16GB-MLX
export LOOP_HKV_SIDECAR_PATH=$LOOP_HKV_MODEL_DIR/mimimo_optB_mlx_bf16.safetensors
export LOOP_HKV_PLE_DIR=/path/to/Qwen4-35B-A3B-BF16-PLE
```

### CLI

```bash
# Check versions and native backend status
loop-hkv info

# Run generation with 12-layer Loop-HKV NVMe paging and Zero-Probe 24D dynamic routing
loop-hkv run \
  --prompt "What is the capital city of France? Reply with ONLY one word." \
  --mode bandit_rl1 \
  --router-policy 0.02 \
  --hot-window 512 \
  --refresh-interval 16 \
  --max-tokens 32
```

### Python API

```python
import os
from horizonkv.crypto import generate_l4_key
from transformers import AutoTokenizer
from loop_hkv import (
    attach_loop_hkv,
    close_loop_cache,
    generate_loop_hkv,
    load_loop_model,
    load_loop_session,
    prefill_loop_hkv,
    save_loop_session,
)

model_dir = os.environ["LOOP_HKV_MODEL_DIR"]
model, _cfg, _ple = load_loop_model()  # reads LOOP_HKV_* env vars (or pass paths explicitly)
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

# 1. Attach Loop-HKV (zero weight copy, all 12 QSA layers paged to NVMe L4)
key = generate_l4_key()
attach_loop_hkv(
    model,
    nvme_dir="/path/to/nvme_scratch",
    hot_window=512,
    refresh_interval=16,
    encrypt_l4=True,
    encryption_key=key,
    exact_select=True,  # opt-in exact 128K+ decode top-k recall (HKV >=0.5.2)
)

# 2. Prefill & save encrypted 48-slot session
caches = model.make_cache()
ids = tok.encode("Long document...", add_special_tokens=True)
prefill_loop_hkv(model, ids, caches, chunk_size=1024, use_pass2=True)
save_loop_session(
    caches,
    "/path/to/session_enc",
    model_fingerprint="qwen4-35b-loop-mimimo-std-v2",
    encryption_key=key,
)
close_loop_cache(caches)  # closes FDs & crypto-shreds ephemeral session key

# 3. Reload immutably (restores execution-order staggered phasing & verifies fingerprint)
reloaded, loop_meta = load_loop_session(
    "/path/to/session_enc",
    expected_model_fingerprint="qwen4-35b-loop-mimimo-std-v2",
    encryption_key=key,
    require_encryption=True,
)
close_loop_cache(reloaded)
```

---

## Verified Hardware Benchmarks (Apple M4 Pro 64 GB)

Measured on `48L Qwen4-35B-A3B-loop-MiMiMo` (`Speed-D3 v2` MLX + `0-RAM BF16 PLE streaming`), `model_load_s = 4.77s`, `model_active_gb = 16.131 GB`, `hot_window = 512`, `refresh_interval = 16`, recorded with `horizonkv 0.5.1` (`native_zig = false`; `v0.7.0` keeps the same default path unless `exact_select=True` is enabled).

Raw receipts:
- [`benchmarks/results/loop_hkv_bench_receipt.json`](benchmarks/results/loop_hkv_bench_receipt.json)
- [`benchmarks/results/loop_hkv_verified_extras.json`](benchmarks/results/loop_hkv_verified_extras.json)
- [`benchmarks/results/loop_hkv_zero_probe_live_verify.json`](benchmarks/results/loop_hkv_zero_probe_live_verify.json)

### 1. Long-Context O(1) Scaling (8K → 128K)

| Context | QSA GPU (post-prefill) | QSA GPU (post-decode) | NVMe L4 Disk | MLX Peak RAM | Prefill (tok/s) | Decode (tok/s) | p50 / p99 (ms) | NIAH Smoke Test (raw / `Answer: `) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8K | `12.00 MiB` | `61.19 MiB` | `102.87 MiB` | `18.24 GB` | `442.03` | `32.18` | `25.03 / 101.55` | `False` / **`True`** (`392814`) |
| 32K | `12.00 MiB` | `61.50 MiB` | `411.41 MiB` | `18.75 GB` | `416.40` | `28.28` | `25.31 / 148.31` | `False` / **`True`** (`584209`) |
| 64K | `12.00 MiB` | `61.52 MiB` | `822.79 MiB` | `18.75 GB` | `396.30` | `29.01` | `25.30 / 141.32` | `False` / **`True`** (`816347`) |
| **128K** | **`12.00 MiB`** | **`61.41 MiB`** | **`1,645.55 MiB`** | **`18.85 GB`** | **`362.01`** | **`24.66`** | **`25.26 / 221.32`** | **`True`** (`249518`) / — |

*Notes:*
- At **128K**, Loop-HKV uses **`61.41 MiB`** post-decode (`12.00 MiB` post-prefill) GPU QSA KV. For reference, **linearly extrapolating** the measured 2K stock BF16 QSA KV (`60.0 MiB × 64`, *not directly run at 128K*) gives `3,840 MiB` (~`62.5×` larger than post-decode). Peak MLX memory grows only `+0.61 GB` from `8K` to `128K` (`18.24 → 18.85 GB`).
- The NIAH table is a **single-needle smoke test** (1 passkey at 35% depth per length, not a full multi-depth RULER grid). On raw prompts ending with `"Reply with ONLY the 6 digits."` (no `"Answer: "` / chat template), `8K/32K/64K` paraphrased the instruction while `128K` directly output `249518`. Adding `"Answer: "` (`loop_hkv_verified_extras.json`) yielded exact match across `2K`, `8K`, `32K`, and `64K`.

### 2. 2K Stock vs Loop-HKV Parity (Single-Prompt Observation)

With `"Answer: "` suffix (`chunk_size = 512`, `hot_window = 512`, `refresh_interval = 16`):

| Variant | Top-1 Agree | Max Logit Err | Mean Logit Err | Stock / HKV Output |
|---|---:|---:|---:|---|
| `base_40L` (unlooped Qwen4) | `True` | `3.5840` | `0.4234` | `741925` / `741925` |
| **`loop_48L` (Loop-MiMiMo)** | **`True`** | **`2.0469`** | **`0.2662`** (`-37.1%`) | **`741925` / `741925`** |

*Note:* Upstream `ashhart/HKV` `v0.5.1` quantizes completed QSA KV blocks into INT8 even when `nvme_dir=None` and `hot_window > seq_len`. Lower INT8 drift on `loop_48L` vs `base_40L` (`0.2662` vs `0.4234`) is a **single-prompt observation**, not a statistically powered benchmark claim.

### 3. Encrypted 32K Session Save / Load Resume (AES-256-GCM)

From `test_c_encrypted_resume_32k` in `loop_hkv_bench_receipt.json`:

| Metric | Value |
|---|---:|
| Context length | `32,768` tokens (all 48 slots saved, 12 QSA re-staggered on reload) |
| Cold prefill time | `78.694 s` |
| Encrypted save time | `0.420 s` |
| Encrypted load time (index/metadata only) | **`0.074 s`** (`1,065.5×` vs cold prefill, *load only*) |
| **End-to-end load + 1st answer decode (`16 tok`)** | **`0.562 s`** (`0.074 s + 0.488 s` — **`~140.0×` faster** than cold prefill) |
| Resumed decode speed | `38.84 tok/s` (`p50 = 25.43 ms`, `p99 = 27.61 ms`) |
| Exact passkey recall | **`True`** (`584209`) |
| Crypto-shredding after `close()` | **`True`** (`L4ShreddedError` verified) |

### 4. Recalibrated `Zero-Probe 24D` Router (`L23 Exit`, Zero Double-Tail)

Calibrated with `benchmarks/calibrate_zero_probe_router.py` (pure-NumPy two-loop L-BFGS Exact-PG, `tau=0.005, l2=0.01`) on `n=150` paired multi-token CoT items (`GSM8K-100 + MATH-500 L3-5 (50)` with `enable_thinking=False`), **5-fold stratified OOF** (matching `mlx_generative_cot_lbfgs_verified.json` exactly):

| Policy `λ` | OOF Acc | OOF Pass-2 Rate | Est. Speedup vs T2 | Eff. tok/s |
|---:|---:|---:|---:|---:|
| Always T1 (40L) | `86.67%` (`130/150`) | `0.00%` | `1.242×` | `42.55` |
| Always T2 (48L) | `88.00%` (`132/150`) | `100.00%` | `1.000×` | `34.18` |
| `0.00` | `89.33%` (`134/150`) | `77.33%` | `1.051×` | `36.04` |
| `0.01` | `89.33%` (`134/150`) | `58.00%` | `1.096×` | `37.04` |
| **`0.02` (default)** | **`88.67%` (`133/150`)** | **`39.33%`** | **`1.162×`** | **`38.59`** |
| `0.05` | `86.00%` (`129/150`) | `10.67%` | `1.164×` | `40.60` |

**Live M4 Pro verification (`loop_hkv_zero_probe_live_verify.json`, `lazy_pass2=True`, `enable_thinking=False`):**
- Calibration feature parity (`gsm8k_000..004`): **`cos(h, cal) = 1.000000`**, **`max|RE - cal| = 0.000000`** across all 5 items.
- End-to-end Loop-HKV (`lam=0.02`, router latency `758–774 μs`):

| Prompt | `used_pass2` | Route Prob | Pass-2 GPU (MiB) | Pass-2 NVMe (MiB) | Output Excerpt |
|---|---:|---:|---:|---:|---|
| `easy_capital` | `False` | `0.1367` | **`0.000`** | **`0.000`** | `Paris` |
| `gsm8k_000` | `False` | `0.1362` | **`0.000`** | **`0.000`** | `To solve this problem, we need...` |
| `gsm8k_002` | `True` | `0.6597` | `0.564` | `0.217` | `Josh bought the house for $80,000...` |
| `gsm8k_004` | `True` | `0.8097` | `0.784` | `0.326` | `Wendi has 20 chickens...` |

---

## Testing & CI

```bash
# Pure-Python/NumPy router tests (no MLX/GPU required; runs on GitHub Actions Linux CI)
pytest -v tests/test_router.py

# Full MLX + HorizonKV integration suite (Apple Silicon)
pytest -v tests/
```

Covers:
1. `ZeroProbe24DRouter` (`0.00`–`0.05`) & `AdaptiveLoopBanditRouter` (`gguf`/`mlx`) validation and determinism.
2. Execution-order staggered phasing (`[1, 5, 3]`) + stock `KVCache` vs Loop-HKV parity.
3. Plaintext and AES-256-GCM encrypted save/load round-trips (bit-identical logits + `L4ShreddedError` crypto-shredding).
4. `lazy_pass2=True` T1-only zero-I/O, single-chunk & multi-chunk `Zero-Probe 24D` routing (`long_ctx_t2_catchup`), `bandit_mc` `candidate_ids` enforcement, Pass-2/Base offset mismatch guard, fail-closed `lazy_pass2`+`encrypt_l4` guard, and CLI safe-flag helper.

---

## Related Releases

- **Preprint (Zenodo v8)**: [https://zenodo.org/records/25677659](https://zenodo.org/records/25677659) · **DOI**: [https://doi.org/10.5281/zenodo.25677659](https://doi.org/10.5281/zenodo.25677659) (Concept DOI: `10.5281/zenodo.25646608`)
- **Model Releases (Hugging Face Collection — All 5 Repos)**: [Qwen4-35B-A3B-loop-MiMiMo Collection](https://huggingface.co/collections/Jakevin/qwen4-35b-a3b-loop-mimimo-6b2e8c01ddc4d4b8846c6757)
- **Upstream HorizonKV Engine**: [https://github.com/ashhart/HKV](https://github.com/ashhart/HKV)

---

## Attribution & License

- MIT License — see [`LICENSE`](LICENSE).
- Built on [`ashhart/HKV`](https://github.com/ashhart/HKV) (`HorizonKV v0.8.0`), `Copyright (c) 2026 Ash Hart` (MIT License), referenced as a git submodule under `third_party/HKV`.
