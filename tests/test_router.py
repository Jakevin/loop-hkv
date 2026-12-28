"""Pure-Python / NumPy router tests (no MLX or GPU required — runs in Linux CI)."""
from __future__ import annotations

import numpy as np
import pytest

from loop_hkv.router import (
    AdaptiveLoopBanditRouter,
    ZeroProbe24DRouter,
    uncertainty_features_from_logits,
)


@pytest.mark.parametrize("lam", ["0.00", "0.01", "0.02", "0.05"])
def test_zero_probe_24d_router_loads_and_scores(lam: str):
    r = ZeroProbe24DRouter(lam=lam)
    assert r.hidden_dim == 2048
    assert r.n_pca == 16
    assert r.n_ent == 8
    assert r.mu_h.shape == (2048,)
    assert r.W_pca.shape == (2048, 16)

    rng = np.random.default_rng(123)
    h = rng.normal(size=(2048,))
    ent = rng.uniform(1.0, 2.5, size=(8,))
    f1 = r.extract_features(h, ent)
    assert len(f1) == 24
    go1, p1 = r.should_loop(h, ent)
    go2, p2 = r.should_loop(h, ent)
    assert 0.0 <= p1 <= 1.0
    assert p1 == p2
    assert go1 == go2


def test_zero_probe_24d_shape_and_policy_validation():
    with pytest.raises(ValueError, match="Unknown policy"):
        ZeroProbe24DRouter(lam="9.99")
    r = ZeroProbe24DRouter(lam="0.02")
    with pytest.raises(ValueError, match="hidden_p1_mean"):
        r.extract_features(np.zeros(128), np.zeros(8))
    with pytest.raises(ValueError, match="router_ents"):
        r.extract_features(np.zeros(2048), np.zeros(4))


@pytest.mark.parametrize("profile", ["gguf", "mlx"])
def test_mc_4way_router_and_uncertainty_features(profile: str):
    r = AdaptiveLoopBanditRouter(profile=profile, lam="0.02")
    easy_feats = uncertainty_features_from_logits([12.0, 0.5, 0.2, 0.1])
    hard_feats = uncertainty_features_from_logits([1.1, 1.0, 0.9, 0.8])
    assert len(easy_feats) == 4
    assert easy_feats[0] < hard_feats[0]  # 1 - p_top1 smaller when confident
    assert easy_feats[3] < hard_feats[3]  # entropy smaller when confident

    p_easy = r.route_prob(easy_feats)
    p_hard = r.route_prob(hard_feats)
    assert 0.0 <= p_easy <= 1.0
    assert 0.0 <= p_hard <= 1.0
    assert p_easy <= p_hard

    with pytest.raises(ValueError, match="at least 2"):
        uncertainty_features_from_logits([1.0])


def test_cli_imports_without_mlx():
    import subprocess
    import sys

    probe = (
        "import sys; "
        "[sys.modules.__setitem__(m, None) for m in ('mlx', 'mlx.core', 'mlx_lm', 'horizonkv', 'palimpsest')]; "
        "import loop_hkv.cli as cli; "
        "assert cli.resolve_cli_lazy_pass2('bandit_rl1', False) is True; "
        "assert cli.resolve_cli_lazy_pass2('bandit_rl1', True) is False; "
        "print('CLI_NO_MLX_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert "CLI_NO_MLX_OK" in proc.stdout
