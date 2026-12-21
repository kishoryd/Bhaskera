"""The Jobs page keeps every ended job Slurm still knows, unless a limit is set."""
from __future__ import annotations

import subprocess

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
    seen = {}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(hub_state.subprocess, "run", fake)
    hub_state.sacct_ended()
    assert seen["cmd"][seen["cmd"].index("-S") + 1] == "2000-01-01"
    hub_state.sacct_ended(72)
    assert seen["cmd"][seen["cmd"].index("-S") + 1] == "now-72hours"
