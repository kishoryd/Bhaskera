"""Context parallelism on mixture-of-experts models: the members' parts of the router balance loss and of the router z-loss
add up to the loss of the whole sequence, with the same gradients (distributed/context_parallel.balance_loss_part,
z_loss_part). Two CPU processes, gloo."""
import datetime
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist

from bhaskera.distributed import context_parallel as cpx
from bhaskera.trainer.moe import global_balance_loss, router_z_loss

LAYERS, TOKENS, EXPERTS, TOP_K = 3, 12, 6, 2


def _inputs():
    """Router logits of every layer for a [2, 12] batch, and a mask with right padding on the second row."""
    g = torch.Generator().manual_seed(7)
    logits = [torch.randn(2 * TOKENS, EXPERTS, generator=g) for _ in range(LAYERS)]
    mask = torch.ones(2, TOKENS, dtype=torch.long)
    mask[1, -4:] = 0
    return logits, mask


def _whole_loss(logits, mask):
    """Balance loss + z-loss of the whole sequence, as the trainer computes them without context parallelism."""
    z = sum(router_z_loss(t, mask) for t in logits) / len(logits)
    return global_balance_loss(logits, EXPERTS, TOP_K, mask) + z


def _reference(mask):
    """The loss and the gradient of every layer's logits, on the whole sequence."""
    logits, _ = _inputs()
    for t in logits:
        t.requires_grad_(True)
    loss = _whole_loss(logits, mask)
    loss.backward()
    return loss.item(), [t.grad for t in logits]


def _member_rows(t, rank, size):
    """The rows of this member's piece: tokens are [b, s] flattened, the piece is a slice of s."""
    piece = TOKENS // size
    return t.reshape(2, TOKENS, -1)[:, rank * piece:(rank + 1) * piece].reshape(-1, t.shape[-1])


def _run(rank, size, port, use_mask, result_dir):
    """One member: its part of the loss (summed over the group) and the gradients of its rows, saved for the test."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size, timeout=datetime.timedelta(seconds=120))
    try:
        group = cpx.CPGroup(None, dist.group.WORLD, size, rank, list(range(size)))
        logits, mask = _inputs()
        mine = [_member_rows(t, rank, size).clone().requires_grad_(True) for t in logits]
        piece_mask = mask if use_mask else None
        part = cpx.balance_loss_part(mine, EXPERTS, TOP_K, piece_mask, group) + cpx.z_loss_part(mine, piece_mask, group)
        part.backward()
        total = part.detach().clone()
        dist.all_reduce(total, group=group.group)
        torch.save((total.item(), [t.grad for t in mine]), os.path.join(result_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("use_mask", [False, True])
def test_balance_parts_add_up_to_the_whole_sequence(use_mask, tmp_path):
    # fresh processes, not fork: PyTorch cannot fork safely after earlier tests ran autograd here
    size, port = 2, _free_port()
    code = ("from bhaskera.distributed.tests.test_cp_balance import _run; import sys; "
            f"_run(int(sys.argv[1]), {size}, {port}, {use_mask}, {str(tmp_path)!r})")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r)], env=env) for r in range(size)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    _, mask = _inputs()
    ref_loss, ref_grads = _reference(mask if use_mask else None)
    for rank in range(size):
        loss, grads = torch.load(tmp_path / f"rank{rank}.pt")
        assert abs(loss - ref_loss) < 1e-5, (loss, ref_loss)
        for layer, grad in enumerate(grads):
            assert torch.allclose(grad, _member_rows(ref_grads[layer], rank, size), atol=1e-6), layer
