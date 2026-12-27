"""Phase P0: 0-RAM SSD-Streaming BF16 NGramEmbedding for Speed-D3 v2.
Reads 20B BF16 PLE rows directly from safetensors shards on SSD using os.pread
(selectable cached / F_NOCACHE, sequential or 16-thread parallel), eliminating ~8.96 GB
of MLX RAM while restoring full BF16 PLE precision.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import struct
import time
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.qwen4_exp.config import TextArgs
from mlx_lm.models.qwen4_exp.layers import (
    _PRIME_1,
    _keep_last,
    _ngram_multipliers,
    _nth_prime_after,
)

DEFAULT_PLE_BF16_DIR: Optional[Path] = (
    Path(os.environ["LOOP_HKV_PLE_DIR"]) if os.environ.get("LOOP_HKV_PLE_DIR") else None
)
VALID_IO_MODES = ("pread_cached", "pread_nocache", "pread16_cached", "pread16_nocache")


class StreamingNGramEmbedding(nn.Module):
    """0-RAM drop-in replacement for Qwen4-Exp NGramEmbedding reading BF16 shards via os.pread."""

    PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"

    def __init__(
        self,
        args: TextArgs,
        *,
        ple_layer_index: int = 0,
        ple_bf16_dir: Optional[Path | str] = DEFAULT_PLE_BF16_DIR,
        io_mode: str = "pread16_cached",
        cache_mb: int = 0,
    ):
        super().__init__()
        if ple_bf16_dir is None:
            raise ValueError("ple_bf16_dir is required (pass explicitly or set LOOP_HKV_PLE_DIR).")
        if io_mode not in VALID_IO_MODES:
            raise ValueError(f"Unsupported io_mode={io_mode!r}; expected one of {VALID_IO_MODES}")

        self.ngram_size = args.ngram_size
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = (
            args.eos_token_id[0]
            if isinstance(args.eos_token_id, list)
            else args.eos_token_id
        )
        self.dim = args.ple_embed_dim // self.ngram_heads
        self.row_bytes = self.dim * 2  # BF16 = 2 bytes/element -> 256 bytes/row
        self.ple_bf16_dir = Path(ple_bf16_dir)
        self._io_mode = io_mode
        self._cache_cap = max(0, int((cache_mb * 1024 * 1024) // max(1, self.row_bytes)))
        self._row_cache: dict[int, bytes] = {}

        sizes, offsets, total = [], [], 0
        for h in range(self.ngram_heads):
            g = ple_layer_index * self.ngram_heads + h
            s = _nth_prime_after(args.ngram_vocab_size_base - 1, count=g + 1)
            sizes.append(s)
            offsets.append(total)
            total += s
        self.head_vocab_sizes = sizes
        self._head_sizes_np = np.asarray(sizes, dtype=np.int64)
        self._head_offsets_np = np.asarray(offsets, dtype=np.int64)

        mults = _ngram_multipliers(
            vocab_size=args.vocab_size,
            ngram_size=self.ngram_size,
            seed=args.seed + _PRIME_1 * ple_layer_index,
        )
        self._mults = mx.array(mults, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)

        # Open shard files once & index byte offsets for shard_0..shard_127
        idx = json.loads((self.ple_bf16_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        self._file_fds: dict[Path, int] = {}
        headers: dict[Path, tuple[int, dict]] = {}
        shard_fds: list[int] = []
        shard_bases: list[int] = []
        shard_starts: list[int] = []
        cum_rows = 0

        for sid in range(128):
            key = f"{self.PREFIX}.shard_{sid}.weight"
            if key not in wmap:
                raise KeyError(f"Missing {key} in {self.ple_bf16_dir / 'model.safetensors.index.json'}")
            fpath = self.ple_bf16_dir / wmap[key]
            if fpath not in self._file_fds:
                fd = os.open(str(fpath), os.O_RDONLY)
                self._file_fds[fpath] = fd
                with open(fd, "rb", closefd=False) as f:
                    f.seek(0)
                    (hlen,) = struct.unpack("<Q", f.read(8))
                    hjson = json.loads(f.read(hlen))
                    headers[fpath] = (8 + hlen, hjson)
            fd = self._file_fds[fpath]
            base, hjson = headers[fpath]
            meta = hjson[key]
            if meta["dtype"] != "BF16":
                raise ValueError(f"Expected BF16 for {key}, got {meta['dtype']}")
            nrows, dim = int(meta["shape"][0]), int(meta["shape"][1])
            if dim != self.dim:
                raise ValueError(f"Expected dim={self.dim}, got {dim}")
            begin, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if end - begin != nrows * self.row_bytes:
                raise ValueError(f"Size mismatch for {key}")
            shard_fds.append(fd)
            shard_bases.append(base + begin)
            shard_starts.append(cum_rows)
            cum_rows += nrows

        if cum_rows < total:
            raise ValueError(f"Truncated BF16 PLE shards: {cum_rows} < {total}")

        self._shard_fds = shard_fds
        self._shard_bases = np.asarray(shard_bases, dtype=np.int64)
        self._shard_starts = np.asarray(shard_starts, dtype=np.int64)
        self._pool = ThreadPoolExecutor(max_workers=16)
        self._override: mx.array | None = None
        self.set_io_mode(io_mode)
        self.reset_stats()

    def set_override(self, emb: mx.array | None) -> None:
        """Supply precomputed [B, S, 2048] BF16 PLE tensor (avoids host I/O inside mx.value_and_grad)."""
        self._override = emb

    @property
    def io_mode(self) -> str:
        return self._io_mode

    def set_io_mode(self, io_mode: str) -> None:
        if io_mode not in VALID_IO_MODES:
            raise ValueError(f"Unsupported io_mode={io_mode!r}; expected one of {VALID_IO_MODES}")
        self._io_mode = io_mode
        nocache = 1 if io_mode.endswith("_nocache") else 0
        for fd in self._file_fds.values():
            try:
                fcntl.fcntl(fd, 48, nocache)  # macOS F_NOCACHE = 48
            except OSError:
                pass

    def reset_stats(self) -> None:
        self.stats = {
            "decode_calls": 0,
            "decode_io_s": 0.0,
            "prefill_calls": 0,
            "prefill_tokens": 0,
            "prefill_unique_rows": 0,
            "prefill_io_s": 0.0,
        }

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for fd in list(getattr(self, "_file_fds", {}).values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._file_fds.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _ngram_tokens(self, history: mx.array) -> list[mx.array]:
        n, eos = self.ngram_size, self.eos_token_id
        new = history.shape[1] - (n - 1)
        tokens = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s : n - 1 - s + new]
            tokens.append(mx.where(tokens[-1] == eos, eos, older))
        return tokens

    def _locate(self, global_row: int) -> tuple[int, int]:
        sid = int(np.searchsorted(self._shard_starts, global_row, side="right")) - 1
        byte_off = int(self._shard_bases[sid]) + (global_row - int(self._shard_starts[sid])) * self.row_bytes
        return self._shard_fds[sid], byte_off

    def _pread_raw(self, req: tuple[int, int]) -> bytes:
        fd, byte_off = req
        return os.pread(fd, self.row_bytes, byte_off)

    def _gather_decode_one(self, rows_16: np.ndarray) -> mx.array:
        """Fast path for B=1, S=1: read 16 x 256B BF16 rows -> mx.bfloat16 [1, 1, 2048]."""
        t0 = time.perf_counter()
        g_rows = rows_16 + self._head_offsets_np
        sids = np.searchsorted(self._shard_starts, g_rows, side="right") - 1
        offs = self._shard_bases[sids] + (g_rows - self._shard_starts[sids]) * self.row_bytes

        buf = bytearray(self.ngram_heads * self.row_bytes)
        rb = self.row_bytes
        if self._cache_cap > 0:
            missing_reqs = []
            missing_pos = []
            for h in range(self.ngram_heads):
                gi = int(g_rows[h])
                cached = self._row_cache.get(gi)
                if cached is not None:
                    buf[h * rb : (h + 1) * rb] = cached
                else:
                    missing_reqs.append((self._shard_fds[int(sids[h])], int(offs[h]), h, gi))
            if missing_reqs:
                if self._io_mode.startswith("pread16_") and len(missing_reqs) > 1:
                    chunks = list(self._pool.map(lambda r: os.pread(r[0], rb, r[1]), missing_reqs))
                else:
                    chunks = [os.pread(r[0], rb, r[1]) for r in missing_reqs]
                for (_, _, h, gi), raw in zip(missing_reqs, chunks):
                    buf[h * rb : (h + 1) * rb] = raw
                    if len(self._row_cache) < self._cache_cap:
                        self._row_cache[gi] = raw
        elif self._io_mode.startswith("pread16_"):
            reqs = [(self._shard_fds[int(sids[h])], int(offs[h])) for h in range(self.ngram_heads)]
            for h, raw in enumerate(self._pool.map(self._pread_raw, reqs)):
                buf[h * rb : (h + 1) * rb] = raw
        else:
            for h in range(self.ngram_heads):
                raw = os.pread(self._shard_fds[int(sids[h])], rb, int(offs[h]))
                buf[h * rb : (h + 1) * rb] = raw

        u16 = np.frombuffer(buf, dtype="<u2").reshape(1, 1, self.ngram_heads * self.dim).copy()
        out = mx.array(u16).view(mx.bfloat16)
        self.stats["decode_calls"] += 1
        self.stats["decode_io_s"] += time.perf_counter() - t0
        return out

    def _gather_prefill(self, rows_bs16: np.ndarray) -> mx.array:
        """Prefill path for B*S > 1: deduplicate global rows, sort by (fd, off), reconstruct [B, S, 2048]."""
        t0 = time.perf_counter()
        B, S, H = rows_bs16.shape
        g_all = (rows_bs16 + self._head_offsets_np[None, None, :]).reshape(-1)
        uniq_g, inv = np.unique(g_all, return_inverse=True)

        sids = np.searchsorted(self._shard_starts, uniq_g, side="right") - 1
        offs = self._shard_bases[sids] + (uniq_g - self._shard_starts[sids]) * self.row_bytes
        fds = np.asarray([self._shard_fds[int(s)] for s in sids], dtype=np.int64)

        order = np.lexsort((offs, fds))
        uniq_u16 = np.empty((len(uniq_g), self.dim), dtype="<u2")
        rb = self.row_bytes

        if self._io_mode.startswith("pread16_") and len(order) >= 8:
            sorted_reqs = [(int(fds[idx]), int(offs[idx])) for idx in order]
            for idx, raw in zip(order, self._pool.map(self._pread_raw, sorted_reqs, chunksize=max(1, len(order) // 32))):
                uniq_u16[idx] = np.frombuffer(raw, dtype="<u2")
        else:
            for idx in order:
                raw = os.pread(int(fds[idx]), rb, int(offs[idx]))
                uniq_u16[idx] = np.frombuffer(raw, dtype="<u2")

        full_u16 = uniq_u16[inv].reshape(B, S, H * self.dim)
        out = mx.array(full_u16).view(mx.bfloat16)
        self.stats["prefill_calls"] += 1
        self.stats["prefill_tokens"] += B * S
        self.stats["prefill_unique_rows"] += len(uniq_g)
        self.stats["prefill_io_s"] += time.perf_counter() - t0
        return out

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        if self._override is not None and cache is None:
            return self._override
        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

        tokens = self._ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * self._mults[0]
        rows = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows_mx = mx.concatenate(rows, axis=-1)
        rows_np = np.asarray(rows_mx, dtype=np.int64)

        if rows_np.shape[0] == 1 and rows_np.shape[1] == 1:
            return self._gather_decode_one(rows_np[0, 0])
        return self._gather_prefill(rows_np)
