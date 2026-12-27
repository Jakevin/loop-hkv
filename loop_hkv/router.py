#!/usr/bin/env python3
"""Standalone RL-1 Contextual Bandit Dynamic Loop Router (zero-GPU inference).

Decides per-prompt whether to stay at Pass-1 (40L / T=1) or invoke Pass-2 (48L / T=2)
using the 4D logit-uncertainty state extracted at Pass-1 exit:
  x = [1 - p_top1, -(p_top1 - p_top2), -(l_top1 - l_top2), entropy(p)]

Trained via Exact Policy Gradient (Exact-PG) maximizing E[y(a) - lambda * a + tau * H(pi)].
Zero external dependencies at inference time (only `numpy` or stdlib `math`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence


def uncertainty_features_from_logits(logits: Sequence[float]) -> list[float]:
    """Extract 4D uncertainty features from candidate logits (e.g. A/B/C/D or top-k)."""
    vals = [float(v) for v in logits]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    probs = [e / z for e in exps]
    s_l = sorted(vals, reverse=True)
    s_p = sorted(probs, reverse=True)
    p1 = s_p[0]
    p2 = s_p[1] if len(s_p) > 1 else 0.0
    l1 = s_l[0]
    l2 = s_l[1] if len(s_l) > 1 else -20.0
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return [1.0 - p1, -(p1 - p2), -(l1 - l2), ent]


class AdaptiveLoopBanditRouter:
    """Zero-overhead linear-policy contextual bandit router for Pass-1 vs Pass-2 depth."""

    def __init__(self, weights_path: str | Path, profile: str = "gguf", lam: str = "0.05"):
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
        """Returns (invoke_pass2, probability)."""
        p = self.route_prob(uncertainty_features_from_logits(logits))
        return (p >= threshold), p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Smoke-test RL-1 Adaptive Loop Bandit Router")
    ap.add_argument("--weights", default="rl_bandit_router_weights.json")
    ap.add_argument("--profile", default="gguf", choices=["gguf", "mlx"])
    ap.add_argument("--lam", default="0.05")
    ap.add_argument("--logits", default="10.0,2.0,1.0,0.5", help="Comma-separated logits")
    args = ap.parse_args()
    router = AdaptiveLoopBanditRouter(args.weights, profile=args.profile, lam=args.lam)
    vals = [float(x) for x in args.logits.split(",")]
    go, prob = router.should_loop(vals)
    print(f"profile={args.profile} lam={args.lam} logits={vals} -> pass2={go} (p={prob:.4f}) | oof={router.oof_metrics}")
