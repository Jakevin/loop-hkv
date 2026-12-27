# Loop-HKV

**Loop-aware HorizonKV (NVMe L4 KV paging + AES-256-GCM session persistence) for 48L `Qwen4-35B-A3B-loop-MiMiMo` (`Speed-D3 v2` + `0-RAM BF16 PLE streaming`) on Apple Silicon.**

Built directly on top of the MIT-licensed [`ashhart/HKV`](https://github.com/ashhart/HKV) (`horizonkv v0.5.1`) engine — reusing its QSA NVMe L4 paging, INT8 block quantization, SHA-256 session manifests, AES-256-GCM AEAD encryption, and crypto-shredding with zero reinvented wheel.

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
   ├──► [RL-1 Contextual Bandit / Margin Router]  (~0.8–1.3 ms CPU, lazy_pass2=True)
   │       ├─ Easy (T1): skip Pass-2  ──► 0.0 MiB Pass-2 GPU KV, 0.0 MiB Pass-2 NVMe I/O
   │       └─ Hard (T2): hydrate Pass-2 slots 40..47 on demand
   │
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

### What Loop-HKV Adds on Top of `ashhart/HKV` (`v0.5.1`)

- **Unified 12-layer execution-order phasing**: Staggers `refresh_phase` and `flush_phase` across all **10 base + 2 Pass-2 = 12 QSA** layers in **TRUE forward execution order** (`base 3,7,11,15,19,23 → pass2 19(slot 43),23(slot 47) → base 27,31,35,39`) both at attach time and after session reload (fixing `load_qwen4_session`'s slot-index ordering).
- **`CacheList` vs `HorizonQwen4LayerCache` mask compatibility**: Unwraps attention cache safely in `LoopMiMiMoModel` so chunked prefill and decode work identically against stock `KVCache` and `HorizonQwen4LayerCache`.
- **Lazy Pass-2 allocation (`lazy_pass2=True`)**: Defers Pass-2 cache allocation (`slots 40..47`) until the RL-1 bandit actually invokes Pass-2. Easy prompts incur **`0.0 MiB` Pass-2 GPU KV and `0.0 MiB` Pass-2 NVMe I/O**. Fail-closed guard raises `ValueError` if `lazy_pass2=True` is combined with `encrypt_l4=True` / `encryption_key` (to prevent unencrypted Pass-2 hydration).
- **Long-context T2 catch-up & FD safety**: Rebuilds aligned 48-slot T2 caches if T2 triggers after multi-chunk T1 prefill, and explicitly closes duped `tail_snap` / replaced tail caches in bandit mode.
- **Split telemetry**: Reports GPU KV, NVMe disk bytes, and L4 read/write I/O broken down across **Base 10 QSA**, **Pass-2 2 QSA**, and **36 GDN** linear states.

---

## Quickstart

### Install (without modifying existing MLX / transformers)

```bash
git clone --recurse-submodules https://github.com/Jakevin/loop-hkv.git
cd loop-hkv
pip install --no-deps -e third_party/HKV
pip install cryptography
pip install --no-deps -e .
```

### CLI

```bash
# Check versions and native backend status
loop-hkv info

# Run generation with 12-layer Loop-HKV NVMe paging and RL-1 dynamic depth routing
loop-hkv run \
  --prompt "What is the capital city of France? Reply with ONLY one word." \
  --mode bandit_rl1 \
  --hot-window 512 \
  --refresh-interval 16 \
  --max-tokens 32
```

### Python API

```python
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
from loop_hkv.model import DEFAULT_COMPACT_MODEL, DEFAULT_SIDECAR_V2
from loop_hkv.ple_stream import DEFAULT_PLE_BF16_DIR

model, _cfg, _ple = load_loop_model(
    DEFAULT_COMPACT_MODEL,
    DEFAULT_SIDECAR_V2,
    DEFAULT_PLE_BF16_DIR,
)
tok = AutoTokenizer.from_pretrained(str(DEFAULT_COMPACT_MODEL), local_files_only=True)

# 1. Attach Loop-HKV (zero weight copy, all 12 QSA layers paged to NVMe L4)
key = generate_l4_key()
attach_loop_hkv(
    model,
    nvme_dir="/path/to/nvme_scratch",
    hot_window=512,
    refresh_interval=16,
    encrypt_l4=True,
    encryption_key=key,
)

# 2. Prefill & save encrypted 48-slot session
caches = model.make_cache()
ids = tok.encode("Long document...", add_special_tokens=True)
prefill_loop_hkv(model, ids, caches, chunk_size=1024, use_pass2=True)
save_loop_session(caches, "/path/to/session_enc", encryption_key=key)
close_loop_cache(caches)  # closes FDs & crypto-shreds ephemeral session key

# 3. Reload immutably (restores execution-order staggered phasing)
reloaded, loop_meta = load_loop_session(
    "/path/to/session_enc",
    encryption_key=key,
    require_encryption=True,
)
close_loop_cache(reloaded)
```

---

## Verified Hardware Benchmarks (Apple M4 Pro 64 GB)

Measured on `48L Qwen4-35B-A3B-loop-MiMiMo` (`Speed-D3 v2` MLX + `0-RAM BF16 PLE streaming`), `model_load_s = 4.77s`, `model_active_gb = 16.131 GB`, `hot_window = 512`, `refresh_interval = 16`, `horizonkv 0.5.1` (`native_zig = false`).

Raw receipts:
- [`benchmarks/results/loop_hkv_bench_receipt.json`](benchmarks/results/loop_hkv_bench_receipt.json)
- [`benchmarks/results/loop_hkv_verified_extras.json`](benchmarks/results/loop_hkv_verified_extras.json)

### 1. Long-Context O(1) Scaling (8K → 128K)

| Context | QSA GPU (post-prefill) | QSA GPU (post-decode) | NVMe L4 Disk | MLX Peak RAM | Prefill (tok/s) | Decode (tok/s) | p50 / p99 (ms) | NIAH Recall (raw / `Answer: `) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8K | `12.00 MiB` | `61.19 MiB` | `102.87 MiB` | `18.24 GB` | `442.03` | `32.18` | `25.03 / 101.55` | `False` / **`True`** (`392814`) |
| 32K | `12.00 MiB` | `61.50 MiB` | `411.41 MiB` | `18.75 GB` | `416.40` | `28.28` | `25.31 / 148.31` | `False` / **`True`** (`584209`) |
| 64K | `12.00 MiB` | `61.52 MiB` | `822.79 MiB` | `18.75 GB` | `396.30` | `29.01` | `25.30 / 141.32` | `False` / **`True`** (`816347`) |
| **128K** | **`12.00 MiB`** | **`61.41 MiB`** | **`1,645.55 MiB`** | **`18.85 GB`** | **`362.01`** | **`24.66`** | **`25.26 / 221.32`** | **`True`** (`249518`) / — |

*Notes:*
- At **128K**, a stock 48L QSA BF16 KV cache requires **`3,840 MiB`** (`60.0 MiB × 64`) on GPU vs **`61.41 MiB`** post-decode (`12.00 MiB` post-prefill) in Loop-HKV (**`62.5×` smaller GPU QSA KV**), while peak MLX memory grows only `+0.61 GB` from `8K` to `128K` (`18.24 → 18.85 GB`).
- On the original raw benchmark prompt (ending with `"Reply with ONLY the 6 digits."` without `"Answer: "` or chat template), `8K/32K/64K` continued echoing/paraphrasing the prompt instruction while `128K` directly output `249518`. Appending `"Answer: "` (in `loop_hkv_verified_extras.json`) yielded **100% exact recall** across `2K`, `8K`, `32K`, and `64K` at the same `12.0 MiB` post-prefill GPU footprint.

### 2. 2K Stock vs Loop-HKV Parity

With `"Answer: "` suffix (`chunk_size = 512`, `hot_window = 512`, `refresh_interval = 16`):

| Variant | Top-1 Agree | Max Logit Err | Mean Logit Err | Stock / HKV Output |
|---|---:|---:|---:|---|
| `base_40L` (unlooped Qwen4) | `True` | `3.5840` | `0.4234` | `741925` / `741925` |
| **`loop_48L` (Loop-MiMiMo)** | **`True`** | **`2.0469`** | **`0.2662`** (`-37.1%`) | **`741925` / `741925`** |

*Note on INT8 drift:* Upstream `ashhart/HKV` `v0.5.1` always quantizes completed QSA KV blocks into INT8 (even when `nvme_dir=None` and `hot_window > seq_len`). In both our diagnostic sweep and the `chunk=512` parity test, **48L Loop-MiMiMo exhibited 27%–46% lower mean INT8 logit drift** than unlooped 40L Qwen4.

### 3. Encrypted 32K Session Save / Load Resume (AES-256-GCM)

From `test_c_encrypted_resume_32k` in `loop_hkv_bench_receipt.json`:

| Metric | Value |
|---|---:|
| Context length | `32,768` tokens (all 48 slots saved, 12 QSA re-staggered on reload) |
| Cold prefill time | `78.694 s` |
| Encrypted save time | `0.420 s` |
| Encrypted load time | **`0.074 s`** (**`1,065.5×` faster** than cold prefill) |
| Resumed decode speed | `38.84 tok/s` (`p50 = 25.43 ms`, `p99 = 27.61 ms`) |
| Exact passkey recall | **`True`** (`584209`) |
| Crypto-shredding after `close()` | **`True`** (`L4ShreddedError` verified) |

### 4. RL-1 Contextual Bandit + `lazy_pass2=True`

From `lazy_pass2_bandit_rl1` in `loop_hkv_verified_extras.json`:

| Case | `used_pass2` | Route Prob | Router (μs) | Pass-2 GPU (MiB) | Pass-2 NVMe (MiB) | Pass-2 R/W (MiB) | Output Excerpt |
|---|---:|---:|---:|---:|---:|---:|---|
| `easy_capital_raw` | `False` | `0.3186` | `1065.5` | **`0.0`** | **`0.0`** | **`0.0 / 0.0`** | `Paris, the capital city of France, is` |
| `easy_math_chat` | `False` | `0.1843` | `876.1` | **`0.0`** | **`0.0`** | **`0.0 / 0.0`** | `The user asks "What is 2 +` |
| `easy_mcq_chat` | `False` | `0.1725` | `802.8` | **`0.0`** | **`0.0`** | **`0.0 / 0.0`** | `The question is a simple multiple choice...` |
| `hard_mcq_raw` | `True` | `0.9219` | `856.5` | `0.176` | `0.054` | `0.504 / 0.054` | `B) Paris\nThe capital of France is Paris` |
| `hard_graph_raw` | `True` | `0.9509` | `809.4` | `0.521` | `0.234` | `2.205 / 0.234` | `A\nExplanation:\nIn a minimal 3` |

*(In the initial `test_d_bandit_lazy_pass2` run inside `loop_hkv_bench_receipt.json`, the un-templated completion prompt `"The capital city of France is"` elicited a multiple-choice blank-fill with high entropy and therefore correctly routed to T2 at `p=0.969`.)*

---

## Testing

```bash
pytest -v tests/test_loop_hkv.py
```

Covers:
1. Unified execution-order staggered phasing (`[1, 5, 3]`) + stock `KVCache` vs Loop-HKV parity.
2. Plaintext and AES-256-GCM encrypted save/load round-trips (bit-identical logits + `L4ShreddedError` crypto-shredding).
3. `lazy_pass2=True` T1-only execution guaranteeing `0.0 B` Pass-2 GPU KV and `0.0 B` Pass-2 NVMe I/O.

---

## Related Releases

- **Preprint (Zenodo v8)**: [https://zenodo.org/records/25677659](https://zenodo.org/records/25677659) · **DOI**: [https://doi.org/10.5281/zenodo.25677659](https://doi.org/10.5281/zenodo.25677659) (Concept DOI: `10.5281/zenodo.25646608`)
- **Model Releases (Hugging Face Collection — All 5 Repos)**: [Qwen4-35B-A3B-loop-MiMiMo Collection](https://huggingface.co/collections/Jakevin/qwen4-35b-a3b-loop-mimimo-6b2e8c01ddc4d4b8846c6757)
- **Upstream HorizonKV Engine**: [https://github.com/ashhart/HKV](https://github.com/ashhart/HKV)

---

## Attribution & License

- MIT License — see [`LICENSE`](LICENSE).
- Built on [`ashhart/HKV`](https://github.com/ashhart/HKV) (`HorizonKV v0.5.1`), `Copyright (c) 2026 Ash Hart` (MIT License), vendored under `third_party/HKV`.
