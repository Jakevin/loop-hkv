#!/usr/bin/env python3
"""Reproducible calibration of the open-ended generative Zero-Probe 24D Exact-PG router.

Calibrates on the paired multi-token CoT dataset (`n=150`: GSM8K-100 + MATH-500 L3-5 (50))
collected strictly at Pass-1 L23 exit (zero double-tail compute):
  - `hidden`: 2048D Pass-1 exit 4-stream mean hidden state -> PCA-16
  - `router_ents`: 8D Pass-1 L16..23 top-8 MoE router entropies
  - Reward: r_i(a; lam) = y_i(a) - lam * a

Uses pure NumPy (two-loop L-BFGS with Armijo backtracking line search) so it runs without scipy.
Exports:
  - `loop_hkv/rl_zero_probe_24d_weights.npz` (`mu_h`, `W_pca` in float32)
  - `loop_hkv/rl_zero_probe_24d_meta.json` (schema, per-lambda `mean`, `std`, `w`, `b`, 5-fold OOF metrics)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_NPZ = Path("/Volumes/1Tb/projects/qwen4-uncensored-d3/loop_mimimo/results/mlx_generative_cot_features.npz")
DEFAULT_JSON = Path("/Volumes/1Tb/projects/qwen4-uncensored-d3/loop_mimimo/results/mlx_generative_dynamic_routing.json")
OUT_DIR = Path(__file__).resolve().parent.parent / "loop_hkv"
LAMBDAS = [0.0, 0.01, 0.02, 0.05]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def exact_mcnemar(cand: np.ndarray, base: np.ndarray) -> dict:
    b = int(np.sum((cand == 1) & (base == 0)))
    c = int(np.sum((cand == 0) & (base == 1)))
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) * (0.5 ** m))
    return {"b": b, "c": c, "delta_pp": round(100.0 * (b - c) / max(1, len(cand)), 2), "p": float(f"{p:.6g}")}


def stratified_kfold(strata: list[tuple], k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: dict[tuple, list[int]] = {}
    for i, s in enumerate(strata):
        buckets.setdefault(s, []).append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    for s in sorted(buckets):
        arr = np.array(buckets[s], dtype=int)
        rng.shuffle(arr)
        for pos, idx in enumerate(arr):
            folds[pos % k].append(int(idx))
    return [np.array(sorted(f), dtype=int) for f in folds]


def fit_exact_pg_lbfgs(
    X_tr: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    lam: float,
    tau: float = 0.005,
    l2: float = 1e-2,
    max_iter: int = 200,
    m_hist: int = 10,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy two-loop L-BFGS minimizing negative regularized Exact-PG objective."""
    n, d = X_tr.shape
    adv = (y1 - y0) - lam
    Xb = np.concatenate([X_tr, np.ones((n, 1), dtype=np.float64)], axis=1)

    def obj_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xb @ th, -25.0, 25.0)
        p = sigmoid(z)
        eps = 1e-12
        ent = -(p * np.log(p + eps) + (1.0 - p) * np.log(1.0 - p + eps))
        val = float(np.mean(p * adv + tau * ent)) - 0.5 * l2 * float(np.dot(th[:d], th[:d]))
        dp = p * (1.0 - p)
        d_ent = -(np.log(p + eps) - np.log(1.0 - p + eps))
        gz = (adv + tau * d_ent) * dp / n
        g = Xb.T @ gz
        g[:d] -= l2 * th[:d]
        return -val, -g

    th = np.zeros(d + 1, dtype=np.float64)
    f, g = obj_grad(th)
    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(g, ord=np.inf))
        if gnorm < 1e-8:
            break

        # Two-loop recursion for H_k * g
        q = g.copy()
        alphas: list[float] = []
        for s_k, y_k in zip(reversed(s_list), reversed(y_list)):
            rho = 1.0 / float(np.dot(y_k, s_k))
            a = rho * float(np.dot(s_k, q))
            alphas.append(a)
            q -= a * y_k

        if s_list:
            s_last, y_last = s_list[-1], y_list[-1]
            gamma = float(np.dot(s_last, y_last)) / max(float(np.dot(y_last, y_last)), 1e-12)
            r = gamma * q
        else:
            r = q

        for s_k, y_k, a in zip(s_list, y_list, reversed(alphas)):
            rho = 1.0 / float(np.dot(y_k, s_k))
            b = rho * float(np.dot(y_k, r))
            r += s_k * (a - b)

        direction = -r
        dg = float(np.dot(direction, g))
        if dg >= 0.0:
            direction = -g
            dg = float(np.dot(direction, g))

        step = 1.0
        for _ls in range(30):
            th_new = th + step * direction
            f_new, g_new = obj_grad(th_new)
            if f_new <= f + 1e-4 * step * dg:
                break
            step *= 0.5
        else:
            break

        s_k = th_new - th
        y_k = g_new - g
        th, f, g = th_new, f_new, g_new
        sy = float(np.dot(s_k, y_k))
        if sy > 1e-12:
            if len(s_list) >= m_hist:
                s_list.pop(0)
                y_list.pop(0)
            s_list.append(s_k)
            y_list.append(y_k)

    return th[:d], float(th[d])


def fit_pca_std(H_tr: np.ndarray, RE_tr: np.ndarray, n_comp: int = 16):
    mu_h = H_tr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(H_tr - mu_h, full_matrices=False)
    W_pca = vt[:n_comp].T
    Z_tr = (H_tr - mu_h) @ W_pca
    X_tr = np.concatenate([Z_tr, RE_tr], axis=1)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    return mu_h[0], W_pca, mu[0], sd[0], (X_tr - mu) / sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-npz", default=str(DEFAULT_NPZ))
    ap.add_argument("--routing-json", default=str(DEFAULT_JSON))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--n-comp", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--l2", type=float, default=1e-2)
    args = ap.parse_args()

    npz = np.load(args.features_npz)
    H = npz["hidden"].astype(np.float64)
    RE = npz["router_ents"].astype(np.float64)
    raw = json.loads(Path(args.routing_json).read_text(encoding="utf-8"))
    rows = raw["cot_rows"]
    assert len(rows) == H.shape[0] == RE.shape[0]

    y0 = np.array([int(r["ok_t1"]) for r in rows], dtype=np.float64)
    y1 = np.array([int(r["ok_t2"]) for r in rows], dtype=np.float64)
    t1_s = np.array([float(r["t1"]["total_s"]) for r in rows], dtype=np.float64)
    t2_s = np.array([float(r["t2"]["total_s"]) for r in rows], dtype=np.float64)
    t1_tok = np.array([float(r["t1"]["gen_tokens"]) for r in rows], dtype=np.float64)
    t2_tok = np.array([float(r["t2"]["gen_tokens"]) for r in rows], dtype=np.float64)
    strata = [(r["task"], int(r["ok_t1"]), int(r["ok_t2"])) for r in rows]
    folds = stratified_kfold(strata, k=5, seed=42)

    n = len(rows)
    mu_h_full, W_pca_full, mu_full, sd_full, X_full = fit_pca_std(H, RE, n_comp=args.n_comp)

    policies: dict[str, dict] = {}
    print(f"Calibrating Zero-Probe 24D Exact-PG (n={n}, tau={args.tau}, l2={args.l2}, L-BFGS)...")
    for lam in LAMBDAS:
        oof_p = np.zeros(n, dtype=np.float64)
        for va in folds:
            mask = np.ones(n, dtype=bool)
            mask[va] = False
            tr = np.where(mask)[0]
            mu_h, W_pca, mu, sd, X_tr = fit_pca_std(H[tr], RE[tr], n_comp=args.n_comp)
            Z_va = (H[va] - mu_h[None, :]) @ W_pca
            X_va = (np.concatenate([Z_va, RE[va]], axis=1) - mu[None, :]) / sd[None, :]
            w_f, b_f = fit_exact_pg_lbfgs(X_tr, y0[tr], y1[tr], lam, tau=args.tau, l2=args.l2)
            oof_p[va] = sigmoid(X_va @ w_f + b_f)

        act = (oof_p >= 0.5).astype(int)
        y_sel = np.where(act == 1, y1, y0)
        tot_s = float(np.sum(np.where(act == 1, t2_s, t1_s)))
        tot_tok = float(np.sum(np.where(act == 1, t2_tok, t1_tok)))
        oof_metrics = {
            "lambda": lam,
            "p2_rate_pct": round(100.0 * float(np.mean(act)), 2),
            "correct": int(np.sum(y_sel)),
            "acc_pct": round(100.0 * float(np.mean(y_sel)), 2),
            "est_total_s": round(tot_s, 1),
            "est_speedup_vs_t2": round(float(np.sum(t2_s)) / max(tot_s, 1e-6), 3),
            "eff_tok_s": round(tot_tok / max(tot_s, 1e-6), 2),
            "vs_t1": exact_mcnemar(y_sel.astype(int), y0.astype(int)),
            "vs_t2": exact_mcnemar(y_sel.astype(int), y1.astype(int)),
        }

        w_full, b_full = fit_exact_pg_lbfgs(X_full, y0, y1, lam, tau=args.tau, l2=args.l2)
        lam_key = f"{lam:.2f}"
        policies[lam_key] = {
            "lambda": lam,
            "mean": [round(float(v), 8) for v in mu_full],
            "std": [round(float(v), 8) for v in sd_full],
            "w": [round(float(v), 8) for v in w_full],
            "b": round(float(b_full), 8),
            "oof_metrics": oof_metrics,
        }
        print(
            f"  lam={lam_key}: OOF acc={oof_metrics['acc_pct']:.2f}% ({oof_metrics['correct']}/{n}) "
            f"| p2_rate={oof_metrics['p2_rate_pct']:.2f}% | speedup={oof_metrics['est_speedup_vs_t2']:.3f}x "
            f"| eff_tok_s={oof_metrics['eff_tok_s']:.2f}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "rl_zero_probe_24d_weights.npz"
    meta_path = out_dir / "rl_zero_probe_24d_meta.json"

    np.savez_compressed(
        npz_path,
        mu_h=mu_h_full.astype(np.float32),
        W_pca=W_pca_full.astype(np.float32),
    )
    meta = {
        "schema_version": "1.0",
        "method": f"Zero-Probe 24D Exact-PG (PCA-{args.n_comp} + 8D L16..23 top-8 router entropies, tau={args.tau}, l2={args.l2})",
        "solver": "pure-numpy two-loop L-BFGS",
        "calibration_cohort": "GSM8K-100 + MATH-500 L3-5 (50) [n=150, 5-fold stratified OOF verified]",
        "feature_layout": "concat([ (hidden_p1_mean_2048 - mu_h) @ W_pca, router_ents_l16_23_8 ])",
        "hidden_dim": int(H.shape[1]),
        "n_pca_components": int(args.n_comp),
        "n_router_ent_dims": int(RE.shape[1]),
        "baselines": {
            "n": n,
            "always_t1_acc_pct": round(100.0 * float(np.mean(y0)), 2),
            "always_t1_correct": int(np.sum(y0)),
            "always_t2_acc_pct": round(100.0 * float(np.mean(y1)), 2),
            "always_t2_correct": int(np.sum(y1)),
            "always_t1_total_s": round(float(np.sum(t1_s)), 1),
            "always_t2_total_s": round(float(np.sum(t2_s)), 1),
        },
        "policies": policies,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved:\n  {npz_path} ({npz_path.stat().st_size / 1024:.1f} KiB)\n  {meta_path}")


if __name__ == "__main__":
    main()
