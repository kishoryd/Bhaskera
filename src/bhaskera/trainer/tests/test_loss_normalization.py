"""Loss normalisation over gradient accumulation and ranks, the last short step of an epoch, steps without targets,
the logged grad norm, random-number state and the data cursor on resume. CPU only (gloo for the two-rank test)."""
from __future__ import annotations

import contextlib
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from bhaskera.trainer import loop as L

V, H = 17, 8


class _LM(nn.Module):
    """A causal LM in miniature, with Hugging Face's loss: mean cross-entropy over shifted labels that are not -100."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.head = nn.Linear(H, V)

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False, **_):
        logits = self.head(self.emb(input_ids))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class _Timer:
    def data_wait(self):
        return contextlib.nullcontext()

    def compute_start(self):
        pass

    def compute_end(self):
        pass


def _settings(accum):
    return SimpleNamespace(grad_accum=accum, packed=False, multimodal=False, autocast=False, autocast_dtype=None,
                           aux_loss_weight=0.0, z_loss_weight=0.0)


_PROFILE = SimpleNamespace(is_moe=False, has_aux_loss=False)


def _batch(seed, rows, length, answer):
    """rows x length tokens; only the last `answer` positions of each row are trained on."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (rows, length), generator=g)
    labels = torch.full_like(ids, -100)
    if answer:
        labels[:, -answer:] = ids[:, -answer:]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _reference_grads(model, batches):
    """Mean cross-entropy over every target token of all batches together, as one big batch would give."""
    model.zero_grad()
    num = 0.0
    den = 0
    for b in batches:
        logits = model.head(model.emb(b["input_ids"]))
        tgt = b["labels"][:, 1:].reshape(-1)
        num = num + F.cross_entropy(logits[:, :-1].reshape(-1, V), tgt, ignore_index=-100, reduction="sum")
        den += int((tgt != -100).sum())
    (num / den).backward()
    return [p.grad.clone() for p in model.parameters()], (num / den).item()


def _grads(model):
    return [p.grad.clone() for p in model.parameters()]


def test_unequal_micro_batches_give_the_token_mean():
    torch.manual_seed(0)
    m = _LM()
    batches = [_batch(1, 2, 12, 9), _batch(2, 2, 12, 1)]           # 18 targets against 2: very unequal
    window = L._forward_backward(m, iter(batches), _settings(2), None, _Timer(), _PROFILE, 0, torch.device("cpu"))
    got = _grads(m)
    want, loss = _reference_grads(m, batches)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert window.targets == 2 * 9 + 2 * 1
    assert window.step_loss() == pytest.approx(loss, rel=1e-5)


def test_old_rule_would_differ():
    """Guard: the batches above really do tell the two rules apart, so the test above means something."""
    torch.manual_seed(0)
    m = _LM()
    batches = [_batch(1, 2, 12, 9), _batch(2, 2, 12, 1)]
    m.zero_grad()
    for b in batches:
        (m(**b).loss / 2).backward()
    old = _grads(m)
    want, _ = _reference_grads(m, batches)
    assert any(not torch.allclose(a, b, rtol=1e-3, atol=1e-5) for a, b in zip(old, want))


def test_the_last_short_step_of_an_epoch_is_trained():
    m = _LM()
    it = iter([_batch(i, 1, 8, 4) for i in range(3)])
    w1 = L._forward_backward(m, it, _settings(2), None, _Timer(), _PROFILE, 0, torch.device("cpu"))
    w2 = L._forward_backward(m, it, _settings(2), None, _Timer(), _PROFILE, 1, torch.device("cpu"))
    w3 = L._forward_backward(m, it, _settings(2), None, _Timer(), _PROFILE, 2, torch.device("cpu"))
    assert (w1.micro, w2.micro, w3) == (2, 1, None)


def test_a_step_without_targets_is_skipped_and_a_target_less_micro_batch_adds_nothing():
    m = _LM()
    w = L._forward_backward(m, iter([_batch(1, 2, 8, 0)]), _settings(1), None, _Timer(), _PROFILE, 0, torch.device("cpu"))
    assert w.skipped and all(p.grad is None for p in m.parameters())
    m.zero_grad()
    batches = [_batch(3, 2, 8, 0), _batch(4, 2, 8, 5)]
    L._forward_backward(m, iter(batches), _settings(2), None, _Timer(), _PROFILE, 0, torch.device("cpu"))
    got = _grads(m)
    assert all(torch.isfinite(g).all() for g in got)
    want, _ = _reference_grads(m, batches[1:])
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def _ddp_worker(rank, world, init, out):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    torch.manual_seed(0)
    model = nn.parallel.DistributedDataParallel(_LM())
    mine = [_batch(10 + rank * 2, 2, 12, 9 if rank == 0 else 1), _batch(11 + rank * 2, 2, 12, 3)]
    L._forward_backward(model, iter(mine), _settings(2), None, _Timer(), _PROFILE, 0, torch.device("cpu"))
    if rank == 0:
        torch.save([p.grad.clone() for p in model.module.parameters()], out)
    dist.barrier()
    dist.destroy_process_group()


def test_two_ranks_with_unequal_tokens_match_one_process(tmp_path, monkeypatch):
    out = str(tmp_path / "g.pt")
    # pytest puts package folders such as src/bhaskera/launcher on sys.path (they have no __init__.py), and the spawned
    # workers inherit it: launcher/tokenize.py then hides the standard library's tokenize. Keep them off for the spawn.
    import os
    import sys
    pkg = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # src/bhaskera
    monkeypatch.setattr(sys, "path", [p for p in sys.path
                                      if not os.path.realpath(p or os.getcwd()).startswith(pkg + os.sep)])
    mp.spawn(_ddp_worker, args=(2, f"file://{tmp_path}/pg", out), nprocs=2, join=True)
    torch.manual_seed(0)
    ref = _LM()
    every = [_batch(10, 2, 12, 9), _batch(11, 2, 12, 3), _batch(12, 2, 12, 1), _batch(13, 2, 12, 3)]
    want, _ = _reference_grads(ref, every)
    for a, b in zip(torch.load(out), want):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_full_norm_reads_the_whole_dtensor():
    class _Partial:
        def full_tensor(self):
            return torch.tensor(5.0)

        def item(self):
            return 1.0
    assert L._full_norm(_Partial()) == 5.0
    assert L._full_norm(torch.tensor(2.5)) == 2.5


def test_random_state_round_trip(tmp_path):
    from bhaskera.distributed.checkpoint import _load_rng, _save_rng
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    _save_rng(str(tmp_path))
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    random.seed(9); np.random.seed(9); torch.manual_seed(9)
    assert _load_rng(str(tmp_path))
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == first
    assert not _load_rng(str(tmp_path / "older"))                    # a checkpoint without it still loads


def test_cursor_is_read_back(tmp_path):
    from bhaskera.trainer.checkpointing import read_cursor
    d = tmp_path / "step_0000012"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"step": 12, "epoch": 1, "epoch_batches": 40}))
    assert read_cursor(str(tmp_path), 12) == (1, 40)
    (d / "meta.json").write_text(json.dumps({"step": 12}))
    assert read_cursor(str(tmp_path), 12) is None
    assert read_cursor(str(tmp_path), 99) is None
