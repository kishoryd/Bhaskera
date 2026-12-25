"""
bhaskera.launcher.failure_policy
================================
Ray Train retries a failed worker group up to ``--max-failures`` times. That helps with a lost node or a network
blip, but a GPU that ran out of memory runs out again on the same step, so each retry only reloads the model and
wastes the allocation. This policy stops the run at once when any worker ran out of memory and keeps Ray's own
decision for every other failure.

It plugs into Ray Train V2's internal failure-policy factory. If that module moves in a later Ray, ``install()``
does nothing and Ray's default behaviour (retry everything) stays.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

OOM_MARKS = ("OutOfMemoryError", "CUDA out of memory", "CUDA error: out of memory")


def ran_out_of_memory(error) -> bool:
    """True when any worker of a Ray ``WorkerGroupError`` failed with a GPU out-of-memory error."""
    failures = getattr(error, "worker_failures", None) or {}
    for exc in failures.values():
        text = f"{type(exc).__name__}: {exc}"
        if any(m in text for m in OOM_MARKS):
            return True
    return False


def install() -> bool:
    """Make Ray Train build the policy below for every trainer started in this process. Returns False when the
    Ray internals it needs are not there."""
    try:
        from ray.train.v2._internal.execution.failure_handling import DefaultFailurePolicy
        from ray.train.v2._internal.execution.failure_handling.failure_policy import FailureDecision
        from ray.train.v2.api import data_parallel_trainer
    except ImportError:
        logger.warning("Ray Train failure policy not found: an out-of-memory error will be retried")
        return False

    class StopOnOutOfMemory(DefaultFailurePolicy):
        def make_decision(self, training_failed_error):
            if ran_out_of_memory(training_failed_error):
                logger.error("A GPU ran out of memory. Not retrying, because the same step would run out again. "
                             "Lower the batch size or sequence length, turn on activation checkpointing, or use FSDP.")
                return FailureDecision.RAISE
            return super().make_decision(training_failed_error)

    data_parallel_trainer.create_failure_policy = StopOnOutOfMemory
    return True
