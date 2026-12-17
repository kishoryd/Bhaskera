"""
bhaskera.launcher.diagnostics
==============================
Quick check of the GPUs a job can see: every worker joins one NCCL group, an all-reduce in bfloat16 gives the
right answer, and the all-reduce bandwidth is measured (bus bandwidth, the number nccl-tests reports, so it can be
compared with the hardware's figure).

Usage, inside a job where Ray is running (``bhaskera-diag``):
    python -m bhaskera.launcher.diagnostics --num-workers 4
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

import torch
import torch.distributed as dist


def _diag_worker(config):
    """Ray Train worker that runs the checks."""
    import ray.train
    ctx = ray.train.get_context()
    rank, local_rank, world = ctx.get_world_rank(), ctx.get_local_rank(), ctx.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t = torch.ones(1, device=device, dtype=torch.bfloat16) * rank
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    expected = sum(range(world))
    assert abs(t.item() - expected) < 0.5, f"all-reduce gave {t.item()} on rank {rank}, expected {expected}"

    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())

    mb = int(config.get("mb", 256))
    iters = int(config.get("iters", 20))
    buf = torch.ones(mb * 1024 * 1024 // 4, device=device)          # float32
    for _ in range(3):                                                # warm-up: NCCL sets up its channels on first use
        dist.all_reduce(buf)
    torch.cuda.synchronize(); dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(buf)
    torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / iters
    size = buf.numel() * 4
    algbw = size / sec / 1e9
    busbw = algbw * 2 * (world - 1) / world

    if rank == 0:
        props = torch.cuda.get_device_properties(device)
        nodes = sorted(set(hosts))
        print(f"\n{'=' * 56}")
        print("  ExaAI diagnostics PASSED")
        print(f"  Workers    : {world} GPUs on {len(nodes)} node(s): {', '.join(nodes)}")
        print(f"  GPU        : {props.name} ({props.total_memory // 1024 ** 3} GB)")
        print(f"  All-reduce : {mb} MB in float32, {iters} times after 3 warm-up calls, {sec * 1000:.1f} ms each")
        print(f"  Bandwidth  : bus {busbw:.1f} GB/s, algorithm {algbw:.1f} GB/s"
              f" ({'between nodes' if len(nodes) > 1 else 'inside one node'})")
        print(f"{'=' * 56}\n", flush=True)

    # Free the buffers and close the NCCL group here, while every worker is still alive. Left to the end of the
    # process, NCCL's teardown races the CUDA context and can abort a worker after the checks have passed.
    del buf, t
    torch.cuda.synchronize()
    dist.barrier()
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def main():
    p = argparse.ArgumentParser(prog="bhaskera-diag", description="Check the GPUs of this job: NCCL, bfloat16 and all-reduce bandwidth.")
    p.add_argument("--num-workers", type=int, default=None, help="how many GPU workers to check (default: every GPU Ray sees)")
    p.add_argument("--mb", type=int, default=256, help="size of the all-reduce buffer in MB (default 256)")
    p.add_argument("--iters", type=int, default=20, help="timed all-reduce calls (default 20)")
    args = p.parse_args()

    import ray
    from ray.train import RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    ray.init(ignore_reinit_error=True, log_to_driver=True)
    num_workers = args.num_workers or int(ray.cluster_resources().get("GPU", 0)) or torch.cuda.device_count()
    try:
        TorchTrainer(
            train_loop_per_worker=_diag_worker,
            train_loop_config={"mb": args.mb, "iters": args.iters},
            scaling_config=ScalingConfig(num_workers=num_workers, use_gpu=True),
            run_config=RunConfig(name="bhaskera-diagnostics"),
        ).fit()
    except Exception as e:                       # say it plainly; the Ray traceback above has the details
        print(f"\nExaAI diagnostics FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
