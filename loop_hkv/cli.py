"""CLI entrypoint for `loop-hkv`."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from loop_hkv.attach import attach_loop_hkv
from loop_hkv.engine import generate_loop_hkv
from loop_hkv.model import DEFAULT_COMPACT_MODEL, DEFAULT_SIDECAR_V2, load_loop_model
from loop_hkv.ple_stream import DEFAULT_PLE_BF16_DIR
from loop_hkv.session import close_loop_cache


def main() -> None:
    ap = argparse.ArgumentParser(description="Loop-HKV: HorizonKV NVMe L4 for 48L Qwen4-loop-MiMiMo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show version and HorizonKV backend status")

    p_run = sub.add_parser("run", help="Run generation with Loop-HKV")
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--model-dir", default=str(DEFAULT_COMPACT_MODEL))
    p_run.add_argument("--sidecar", default=str(DEFAULT_SIDECAR_V2))
    p_run.add_argument("--ple-dir", default=str(DEFAULT_PLE_BF16_DIR))
    p_run.add_argument("--nvme-dir", default=None)
    p_run.add_argument("--hot-window", type=int, default=512)
    p_run.add_argument("--refresh-interval", type=int, default=16)
    p_run.add_argument("--mode", default="always_t2", choices=["always_t2", "always_t1", "bandit_rl1", "bandit_margin"])
    p_run.add_argument("--max-tokens", type=int, default=64)
    p_run.add_argument("--encrypt", action="store_true")

    args = ap.parse_args()
    if args.cmd == "info":
        import horizonkv
        from loop_hkv import __version__

        print(json.dumps({
            "loop_hkv": __version__,
            "horizonkv": horizonkv.__version__,
            "native_zig": horizonkv.native_available(),
        }, indent=2))
        return

    from transformers import AutoTokenizer

    model, _cfg, _ple = load_loop_model(args.model_dir, args.sidecar, args.ple_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tmp = tempfile.mkdtemp(prefix="loop_hkv_") if args.nvme_dir is None else args.nvme_dir
    attach_loop_hkv(
        model,
        nvme_dir=tmp,
        hot_window=args.hot_window,
        refresh_interval=args.refresh_interval,
        encrypt_l4=args.encrypt,
        lazy_pass2=(args.mode != "always_t2"),
    )
    caches = model.make_cache()
    try:
        ids = tok.encode(args.prompt, add_special_tokens=True)
        text, _gen, stats = generate_loop_hkv(
            model, tok, ids, caches, max_tokens=args.max_tokens, routing_mode=args.mode
        )
        print(text)
        print("\n--- STATS ---")
        print(json.dumps(stats, indent=2))
    finally:
        close_loop_cache(caches)


if __name__ == "__main__":
    main()
