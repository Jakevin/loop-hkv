#!/usr/bin/env python3
"""Zero-GPU Contextual Bandit Dynamic Loop Routers for 48L Qwen4-loop-MiMiMo.

Two calibrated routers are provided:
  1. `ZeroProbe24DRouter` (DEFAULT for open-ended generation at L23 exit — ZERO double-tail!):
     Uses 16 PCA components of the Pass-1 exit 4-stream mean hidden state (2048D)
     concatenated with 8D Pass-1 L16..23 top-8 MoE router entropies.
     Calibrated via pure-NumPy L-BFGS Exact-PG on paired multi-token CoT data
     (`n=150`: GSM8K-100 + MATH-500 L3-5 (50), 5-fold stratified OOF verified).
  2. `AdaptiveLoopBanditRouter` (for 4-way multiple-choice `candidate_ids` ONLY):
     Uses 4D uncertainty features over the 4 candidate-choice logits (`A/B/C/D`).
     Calibrated via Exact-PG on MC-1070 (MMLU-570 + ARC-C-500, 5-fold stratified OOF verified).

Zero MLX / GPU / scipy dependencies at inference time (only stdlib `math` + `numpy`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_ZERO_PROBE_WEIGHTS = Path(__file__).with_name("rl_zero_probe_24d_weights.npz")
DEFAULT_ZERO_PROBE_META = Path(__file__).with_name("rl_zero_probe_24d_meta.json")
DEFAULT_MC_ROUTER_WEIGHTS = Path(__file__).with_name("rl_bandit_router_weights.json")


def uncertainty_features_from_logits(logits: Sequence[float]) -> list[float]:
    """Extract 4D uncertainty features from candidate logits (e.g. A/B/C/D)."""
    vals = [float(v) for v in logits]
    if len(vals) < 2:
        raise ValueError(f"Expected at least 2 candidate logits, got {len(vals)}")
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    probs = [e / z for e in exps]
    s_l = sorted(vals, reverse=True)
    s_p = sorted(probs, reverse=True)
    p1 = s_p[0]
    p2 = s_p[1]
    l1 = s_l[0]
    l2 = s_l[1]
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return [1.0 - p1, -(p1 - p2), -(l1 - l2), ent]


class ZeroProbe24DRouter:
    """Calibrated open-ended generative router operating strictly at Pass-1 L23 exit.

    Zero double-tail compute: runs BEFORE tail layers L24..39 so Pass-2 is invoked
    on the exact same Pass-1 exit hidden state with no snapshot or re-execution.
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_ZERO_PROBE_WEIGHTS,
        meta_path: str | Path = DEFAULT_ZERO_PROBE_META,
        lam: str = "0.02",
    ):
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if lam not in meta["policies"]:
            avail = sorted(meta["policies"].keys())
            raise ValueError(f"Unknown policy lam={lam!r}; available: {avail}")
        npz = np.load(str(weights_path))
        self.mu_h: np.ndarray = np.asarray(npz["mu_h"], dtype=np.float64).reshape(-1)
        self.W_pca: np.ndarray = np.asarray(npz["W_pca"], dtype=np.float64)
        self.hidden_dim: int = int(meta["hidden_dim"])
        self.n_pca: int = int(meta["n_pca_components"])
        self.n_ent: int = int(meta["n_router_ent_dims"])
        if self.mu_h.shape != (self.hidden_dim,):
            raise ValueError(f"mu_h shape {self.mu_h.shape} != ({self.hidden_dim},)")
        if self.W_pca.shape != (self.hidden_dim, self.n_pca):
            raise ValueError(f"W_pca shape {self.W_pca.shape} != ({self.hidden_dim}, {self.n_pca})")

        spec = meta["policies"][lam]
        self.lam = lam
        self.mean = np.asarray(spec["mean"], dtype=np.float64)
        self.std = np.asarray(spec["std"], dtype=np.float64)
        self.w = np.asarray(spec["w"], dtype=np.float64)
        self.b = float(spec["b"])
        self.oof_metrics: dict = spec.get("oof_metrics", {})

    def extract_features(
        self,
        hidden_p1_mean: Sequence[float] | np.ndarray,
        router_ents: Sequence[float] | np.ndarray,
    ) -> list[float]:
        h = np.asarray(hidden_p1_mean, dtype=np.float64).reshape(-1)
        re = np.asarray(router_ents, dtype=np.float64).reshape(-1)
        if h.shape != (self.hidden_dim,):
            raise ValueError(f"Expected hidden_p1_mean shape ({self.hidden_dim},), got {h.shape}")
        if re.shape != (self.n_ent,):
            raise ValueError(f"Expected router_ents shape ({self.n_ent},), got {re.shape}")
        z = (h - self.mu_h) @ self.W_pca
        return np.concatenate([z, re], axis=0).tolist()

    def route_prob(
        self,
        hidden_p1_mean: Sequence[float] | np.ndarray,
        router_ents: Sequence[float] | np.ndarray,
    ) -> float:
        feats = np.asarray(self.extract_features(hidden_p1_mean, router_ents), dtype=np.float64)
        x_norm = (feats - self.mean) / self.std
        z = float(np.dot(self.w, x_norm) + self.b)
        z = max(-25.0, min(25.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def should_loop(
        self,
        hidden_p1_mean: Sequence[float] | np.ndarray,
        router_ents: Sequence[float] | np.ndarray,
        threshold: float = 0.5,
    ) -> tuple[bool, float]:
        """Returns `(invoke_pass2, probability)`."""
        p = self.route_prob(hidden_p1_mean, router_ents)
        return (p >= threshold), p


class AdaptiveLoopBanditRouter:
    """Zero-overhead 4-way multiple-choice bandit router (calibrated on MC-1070 A/B/C/D logits).

    IMPORTANT: Only calibrated when fed the 4 candidate choice logits (`candidate_ids`).
    For open-ended generation, use `ZeroProbe24DRouter` instead.
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_MC_ROUTER_WEIGHTS,
        profile: str = "gguf",
        lam: str = "0.05",
    ):
        data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
        spec = data["profiles"][profile]["policies"][lam]
        self.profile = profile
        self.lam = lam
        self.mean: list[float] = spec["mean"]
        self.std: list[float] = spec["std"]
        self.w: list[float] = spec["w"]
        self.b: float = float(spec["b"])
        self.oof_metrics: dict = spec.get("oof_metrics", {})

    def route_prob(self, features_4d: Sequence[float]) -> float:
        z = self.b
        for xi, mu, sd, wi in zip(features_4d, self.mean, self.std, self.w):
            z += wi * ((float(xi) - mu) / sd)
        z = max(-25.0, min(25.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def should_loop(self, logits: Sequence[float], threshold: float = 0.5) -> tuple[bool, float]:
        """Returns `(invoke_pass2, probability)`."""
        p = self.route_prob(uncertainty_features_from_logits(logits))
        return (p >= threshold), p


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Smoke-test RL-1 Adaptive Loop Bandit Routers")
    ap.add_argument("--weights", default=str(DEFAULT_MC_ROUTER_WEIGHTS))
    ap.add_argument("--profile", default="gguf", choices=["gguf", "mlx"])
    ap.add_argument("--lam", default="0.05")
    ap.add_argument("--logits", default="10.0,2.0,1.0,0.5", help="Comma-separated 4-way candidate logits")
    args = ap.parse_args()
    router = AdaptiveLoopBanditRouter(args.weights, profile=args.profile, lam=args.lam)
    vals = [float(x) for x in args.logits.split(",")]
    go, prob = router.should_loop(vals)
    print(f"profile={args.profile} lam={args.lam} logits={vals} -> pass2={go} (p={prob:.4f}) | oof={router.oof_metrics}")
