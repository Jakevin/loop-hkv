"""CLI entrypoint for `loop-hkv` (keeps top-level imports MLX-free for --help and info)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional


def resolve_cli_lazy_pass2(mode: str, encrypt: bool) -> bool:
    """Compute safe `lazy_pass2` flag (fail-closed guard forbids `lazy_pass2=True` with encryption)."""
    return (mode != "always_t2") and (not encrypt)


def _resolve_model_paths(
    model_dir: Optional[str],
    sidecar: Optional[str],
    ple_dir: Optional[str],
) -> tuple[str, str, str]:
    resolved = {
        "--model-dir / LOOP_HKV_MODEL_DIR": model_dir or os.environ.get("LOOP_HKV_MODEL_DIR"),
        "--sidecar / LOOP_HKV_SIDECAR_PATH": sidecar or os.environ.get("LOOP_HKV_SIDECAR_PATH"),
        "--ple-dir / LOOP_HKV_PLE_DIR": ple_dir or os.environ.get("LOOP_HKV_PLE_DIR"),
    }
    missing = [k for k, v in resolved.items() if not v]
    if missing:
        raise SystemExit(
            "Error: Missing required path(s): "
            + ", ".join(missing)
            + ".\nDownload the backbone + sidecar from "
            "https://huggingface.co/Jakevin/Qwen4-35B-A3B-loop-MiMiMo-SpeedD3-v2-16GB-MLX "
            "and pass the flags or set the environment variables."
        )
    vals = list(resolved.values())
    assert vals[0] and vals[1] and vals[2]
    return vals[0], vals[1], vals[2]


def main() -> None:
    ap = argparse.ArgumentParser(description="Loop-HKV: HorizonKV NVMe L4 for 48L Qwen4-loop-MiMiMo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show version and HorizonKV backend status")

    p_run = sub.add_parser("run", help="Run generation with Loop-HKV")
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--model-dir", default=None, help="Path to Speed-D3 v2 MLX backbone (or env LOOP_HKV_MODEL_DIR)")
    p_run.add_argument("--sidecar", default=None, help="Path to Pass-2 BF16 sidecar (or env LOOP_HKV_SIDECAR_PATH)")
    p_run.add_argument("--ple-dir", default=None, help="Path to BF16 PLE shards (or env LOOP_HKV_PLE_DIR)")
    p_run.add_argument("--nvme-dir", default=None)
    p_run.add_argument("--hot-window", type=int, default=512)
    p_run.add_argument("--refresh-interval", type=int, default=16)
    p_run.add_argument(
        "--mode",
        default="always_t2",
        choices=["always_t2", "always_t1", "bandit_rl1", "bandit_margin"],
    )
    p_run.add_argument("--router-policy", default="0.02", choices=["0.00", "0.01", "0.02", "0.05"])
    p_run.add_argument("--max-tokens", type=int, default=64)
    p_run.add_argument("--encrypt", action="store_true")
    p_run.add_argument(
        "--exact-select",
        action="store_true",
        help="Use certified INT8 resident host index for exact decode top-k selection (HorizonKV >=0.5.2)",
    )

    args = ap.parse_args()
    if args.cmd == "info":
        from loop_hkv import __version__

        try:
            import horizonkv

            hkv_ver: Optional[str] = horizonkv.__version__
            native_zig: Optional[bool] = horizonkv.native_available()
        except ImportError:
            hkv_ver = None
            native_zig = None

        print(
            json.dumps(
                {
                    "loop_hkv": __version__,
                    "horizonkv": hkv_ver,
                    "native_zig": native_zig,
                },
                indent=2,
            )
        )
        return

    model_dir, sidecar, ple_dir = _resolve_model_paths(args.model_dir, args.sidecar, args.ple_dir)
    lazy_pass2 = resolve_cli_lazy_pass2(args.mode, args.encrypt)
    if args.encrypt and args.mode != "always_t2":
        print(
            "[loop-hkv] Notice: --encrypt disables lazy_pass2 so all 12 QSA layers are encrypted up front.",
            file=sys.stderr,
        )

    from transformers import AutoTokenizer
    from loop_hkv.attach import attach_loop_hkv
    from loop_hkv.engine import generate_loop_hkv
    from loop_hkv.model import load_loop_model
    from loop_hkv.session import close_loop_cache

    model, _cfg, _ple = load_loop_model(model_dir, sidecar, ple_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tmp_created = args.nvme_dir is None
    nvme_dir = Path(tempfile.mkdtemp(prefix="loop_hkv_")) if tmp_created else Path(args.nvme_dir)
    caches = None
    try:
        attach_loop_hkv(
            model,
            nvme_dir=nvme_dir,
            hot_window=args.hot_window,
            refresh_interval=args.refresh_interval,
            encrypt_l4=args.encrypt,
            lazy_pass2=lazy_pass2,
            exact_select=args.exact_select,
        )
        caches = model.make_cache()
        ids = tok.encode(args.prompt, add_special_tokens=True)
        text, _gen, stats = generate_loop_hkv(
            model,
            tok,
            ids,
            caches,
            max_tokens=args.max_tokens,
            routing_mode=args.mode,
            router_policy=args.router_policy,
        )
        print(text)
        print("\n--- STATS ---")
        print(json.dumps(stats, indent=2))
    finally:
        if caches is not None:
            close_loop_cache(caches)
        if tmp_created:
            shutil.rmtree(nvme_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
