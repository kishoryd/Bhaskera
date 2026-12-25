"""An out-of-memory worker failure stops the run; other worker failures keep Ray's retries."""
import pytest

pytest.importorskip("ray.train.v2._internal.execution.failure_handling")

from ray.train import FailureConfig
from ray.train.v2._internal.execution.failure_handling.failure_policy import FailureDecision
from ray.train.v2.api import data_parallel_trainer
from ray.train.v2.api.exceptions import WorkerGroupError

from bhaskera.launcher import failure_policy


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setattr(data_parallel_trainer, "create_failure_policy", data_parallel_trainer.create_failure_policy)
    assert failure_policy.install()
    return data_parallel_trainer.create_failure_policy(FailureConfig(max_failures=2))


def _err(exc):
    return WorkerGroupError("rank 1 failed", {1: exc})


def test_out_of_memory_is_not_retried(policy):
    oom = RuntimeError("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB")
    assert policy.make_decision(_err(oom)) == FailureDecision.RAISE


def test_other_failures_keep_the_retries(policy):
    lost = RuntimeError("The actor died unexpectedly before finishing this task")
    assert policy.make_decision(_err(lost)) == FailureDecision.RETRY
    assert policy.make_decision(_err(lost)) == FailureDecision.RETRY
    assert policy.make_decision(_err(lost)) == FailureDecision.RAISE      # max_failures=2 still applies


def test_out_of_memory_is_found_in_any_rank():
    assert failure_policy.ran_out_of_memory(WorkerGroupError("x", {0: ValueError("bad"), 3: MemoryError("CUDA error: out of memory")}))
    assert not failure_policy.ran_out_of_memory(WorkerGroupError("x", {0: ValueError("bad")}))
