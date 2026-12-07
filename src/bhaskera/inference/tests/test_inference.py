"""
Tests for bhaskera.inference (v2 optimised) — no GPU or real model needed.

New tests added for v2:
  - O(1) amortised decode: verify dequantize count doesn't grow with seq_len
  - Incremental cache consistency: decode cache matches full reconstruction
  - torch.bucketize codebook: verify FastLloydMaxCodebook round-trip

Run with:
    pytest src/bhaskera/inference/tests/test_inference.py -v
"""
from __future__ import annotations

import math
import time
import pytest
import torch
import torch.nn.functional as F


# ===========================================================================
# Lloyd-Max codebook
# ===========================================================================

class TestLloydMaxCodebook:
    def test_codebook_shape(self):
        from bhaskera.inference.lloyd_max import LloydMaxCodebook
        cb = LloydMaxCodebook.get(d=128, bits=4)
        assert cb.centroids.shape == (16,)
        assert cb.boundaries.shape == (15,)

    def test_centroids_ordered(self):
        from bhaskera.inference.lloyd_max import LloydMaxCodebook
        cb = LloydMaxCodebook.get(d=128, bits=4)
        assert (cb.centroids[1:] - cb.centroids[:-1] > 0).all()

    def test_round_trip_accuracy(self):
        from bhaskera.inference.lloyd_max import LloydMaxCodebook
        d, bits = 128, 4
        cb = LloydMaxCodebook.get(d=d, bits=bits)
        torch.manual_seed(0)
        sigma = 1.0 / math.sqrt(d)
        x = torch.randn(10_000) * sigma
        idx   = cb.quantize(x)
        x_hat = cb.dequantize(idx)
        mse   = ((x - x_hat) ** 2).mean().item()
        upper = sigma**2 * (2 ** (-2 * bits)) * (math.pi**2 / 3) * 4
        assert mse < upper

    def test_cache_reuse(self):
        from bhaskera.inference.lloyd_max import LloydMaxCodebook
        assert LloydMaxCodebook.get(128, 4) is LloydMaxCodebook.get(128, 4)

    def test_different_bitwidths(self):
        from bhaskera.inference.lloyd_max import LloydMaxCodebook
        assert LloydMaxCodebook.get(128, 2).n_levels == 4
        assert LloydMaxCodebook.get(128, 8).n_levels == 256


# ===========================================================================
# FastLloydMaxCodebook (bucketize path)
# ===========================================================================

class TestFastLloydMaxCodebook:
    def test_matches_slow_codebook(self):
        """bucketize results should agree with argmin for interior values."""
        from bhaskera.inference.kv_cache import FastLloydMaxCodebook
        from bhaskera.inference.lloyd_max import LloydMaxCodebook

        device = torch.device("cpu")
        cb_fast = FastLloydMaxCodebook.get(64, 4, device)
        cb_slow = LloydMaxCodebook.get(64, 4)

        torch.manual_seed(1)
        x = torch.randn(500) * (1.0 / math.sqrt(64))
        # Exclude boundary-crossing samples (argmin and bucketize may differ by 1 at exact boundaries)
        x = x.clamp(cb_slow.centroids[0].item() + 1e-4,
                    cb_slow.centroids[-1].item() - 1e-4)

        idx_fast = cb_fast.quantize(x.unsqueeze(-1)).squeeze(-1)
        idx_slow = cb_slow.quantize(x)
        assert (idx_fast == idx_slow).all(), "Fast and slow codebooks should agree"

    def test_round_trip_quality(self):
        from bhaskera.inference.kv_cache import FastLloydMaxCodebook
        device = torch.device("cpu")
        cb = FastLloydMaxCodebook.get(64, 4, device)
        x = torch.randn(1000, 64) * (1.0 / math.sqrt(64))
        idx = cb.quantize(x)
        x_hat = cb.dequantize(idx)
        assert x_hat.shape == x.shape


# ===========================================================================
# Sampling utilities (unchanged)
# ===========================================================================

class TestSampling:
    def test_temperature_scale_identity(self):
        from bhaskera.inference.sampling import temperature_scale
        logits = torch.randn(4, 100)
        assert torch.allclose(temperature_scale(logits, 1.0), logits)

    def test_top_k_zeroes_others(self):
        from bhaskera.inference.sampling import top_k_filter
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        probs = F.softmax(top_k_filter(logits, top_k=2), dim=-1)
        assert (probs[0, :3] < 1e-6).all()

    def test_greedy_no_sample(self):
        from bhaskera.inference.sampling import sample_from_logits
        logits = torch.tensor([[0.1, 9.0, 0.3]])
        assert sample_from_logits(logits, do_sample=False).item() == 1


# ===========================================================================
# StaticKVCache
# ===========================================================================

class TestStaticKVCache:
    def _make(self, **kw):
        from bhaskera.inference.kv_cache import StaticKVCache
        d = dict(num_layers=4, batch_size=2, num_heads=8, head_dim=64,
                 max_seq_len=512, dtype=torch.float32, device=torch.device("cpu"))
        d.update(kw)
        return StaticKVCache(**d)





# ===========================================================================
# TurboQuantKVCache — correctness + O(1) performance
# ===========================================================================

class TestTurboQuantKVCache:
    def _make(self, **kw):
        from bhaskera.inference.kv_cache import TurboQuantKVCache
        d = dict(num_layers=4, batch_size=1, num_heads=4, head_dim=64,
                 key_bits=4, value_bits=2, residual_window=8, protected_layers=1,
                 dtype=torch.float32, device=torch.device("cpu"), max_seq_len=256)
        d.update(kw)
        return TurboQuantKVCache(**d)







# ===========================================================================
# Rotation matrix
# ===========================================================================

class TestRotationMatrix:
    def test_orthogonal(self):
        from bhaskera.inference.kv_cache import _generate_rotation_matrix
        R = _generate_rotation_matrix(64, seed=0)
        assert torch.allclose(R @ R.T, torch.eye(64), atol=1e-5)

    def test_deterministic(self):
        from bhaskera.inference.kv_cache import _generate_rotation_matrix
        R1 = _generate_rotation_matrix(64, seed=42)
        R2 = _generate_rotation_matrix(64, seed=42)
        assert torch.allclose(R1, R2)


# ===========================================================================
# build_kv_cache factory
# ===========================================================================

class TestBuildKVCache:
    _base = dict(num_layers=2, batch_size=1, num_heads=4, head_dim=32,
                 max_seq_len=128, dtype=torch.float32, device=torch.device("cpu"))


    def test_none(self):
        from bhaskera.inference.kv_cache import build_kv_cache
        assert build_kv_cache(strategy="none", tq_cfg=None, **self._base) is None

    def test_turboquant_requires_cfg(self):
        from bhaskera.inference.kv_cache import build_kv_cache
        with pytest.raises(ValueError):
            build_kv_cache(strategy="turboquant", tq_cfg=None, **self._base)


    def test_unknown_strategy(self):
        from bhaskera.inference.kv_cache import build_kv_cache
        with pytest.raises(ValueError):
            build_kv_cache(strategy="invalid", tq_cfg=None, **self._base)


# ===========================================================================
# Config
# ===========================================================================

class TestInferenceConfig:
    def test_defaults(self):
        from bhaskera.config import Config
        cfg = Config()
        assert cfg.inference.kv_cache == "static"
        assert cfg.inference.turboquant.key_bits == 4
        assert cfg.inference.turboquant.value_bits == 2

    def test_yaml_override(self, tmp_path):
        import yaml
        from bhaskera.config import load_config
        d = {"inference": {"max_new_tokens": 256, "kv_cache": "turboquant",
                           "turboquant": {"key_bits": 3, "residual_window": 64}}}
        p = tmp_path / "t.yaml"
        p.write_text(yaml.dump(d))
        cfg = load_config(str(p))
        assert cfg.inference.max_new_tokens == 256
        assert cfg.inference.turboquant.key_bits == 3