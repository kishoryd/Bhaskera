"""The Jobs page keeps every ended job Slurm still knows, unless a limit is set."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from bhaskera.launcher import hub_state


def test_no_limit_by_default(monkeypatch):
    monkeypatch.delenv("BHASKERA_JOB_HISTORY_DAYS", raising=False)
    assert hub_state._history_hours() is None
    monkeypatch.setenv("BHASKERA_JOB_HISTORY_DAYS", "all")
    assert hub_state._history_hours() is None
    monkeypatch.setenv("BHASKERA_JOB_HISTORY_DAYS", "7")
    assert hub_state._history_hours() == 168


def test_sacct_asks_for_everything(monkeypatch):
    monkeypatch.delenv("BHASKERA_JOB_HISTORY_DAYS", raising=False)
    seen = []
    monkeypatch.setattr(hub_state, "_sacct_rows", lambda start, timeout: seen.append(start) or [])
    hub_state.sacct_ended()
    hub_state.sacct_ended(72)
    hub_state.sacct_ended(since="2026-12-27T13:00:00")
    assert seen == ["2000-01-01", "now-72hours", "2026-12-27T13:00:00"]
    monkeypatch.setattr(hub_state, "_sacct_rows", lambda start, timeout: (_ for _ in ()).throw(subprocess.SubprocessError("down")))
    assert hub_state.sacct_ended() == []


def test_a_long_history_is_read_line_by_line_and_only_exaai_jobs_are_kept(tmp_path, monkeypatch):
    """A shared account's history can be hundreds of thousands of other jobs; sacct's answer is filtered as it streams."""
    fake = tmp_path / "bin" / "sacct"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho \"$@\" > %s\n"
                    "i=0; while [ $i -lt 3000 ]; do echo \"$((1000+i))|openfoam-run|COMPLETED|0:0|2026-12-01T10:00:00|/scratch/x|cpu|1|00:01:00\"; i=$((i+1)); done\n"
                    "echo '9001|bhaskera-train-a|COMPLETED|0:0|2026-12-02T10:00:00|/w|gpu|2|01:00:00'\n"
                    "echo '9002|my-own-script|FAILED|1:0|2026-12-03T10:00:00|/runs|gpu|1|00:10:00'\n" % (tmp_path / "args"))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    monkeypatch.setattr(hub_state.paths, "run_folder", lambda *a: Path("/runs"))
    got = hub_state._sacct_rows("2000-01-01", 30)
    assert [j["id"] for j in got] == ["9002", "9001"]                       # ExaAI's, and the run folder's own
    assert "-S 2000-01-01" in (tmp_path / "args").read_text()
    fake.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(subprocess.SubprocessError):
        hub_state._sacct_rows("2000-01-01", 30)


def test_the_history_is_read_once_then_only_what_ended_since(monkeypatch):
    monkeypatch.delenv("BHASKERA_JOB_HISTORY_DAYS", raising=False)
    now, asked, answers = [1_800_000_000.0], [], []

    def rows(start, timeout):
        asked.append(start)
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got
    job = lambda i, state="COMPLETED": {"id": str(i), "state": state}
    h = hub_state.EndedHistory(rows, clock=lambda: now[0], margin_s=900)
    answers.append(subprocess.SubprocessError("slurmdbd busy"))
    assert h() == [] and asked == ["2000-01-01"]                           # failed: the whole history is asked for again next time
    answers.append([job(5), job(7)])
    assert [j["id"] for j in h()] == ["7", "5"] and asked[-1] == "2000-01-01"
    now[0] += 60
    answers.append([job(7, "COMPLETED"), job(9, "FAILED")])
    assert [j["id"] for j in h()] == ["9", "7", "5"]
    assert asked[-1] == time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(1_800_000_000.0 - 900))     # since the last look, with a margin
    answers.append(subprocess.SubprocessError("timeout"))
    assert [j["id"] for j in h()] == ["9", "7", "5"]                       # a failed small look keeps what is known
