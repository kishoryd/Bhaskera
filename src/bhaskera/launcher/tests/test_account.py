"""Finding the Slurm account of a user: it is not always the login name."""
from __future__ import annotations

import subprocess

from bhaskera.launcher import account


def fake_sacctmgr(accounts, default="", fails=False):
    """A stand-in for subprocess.run that answers like sacctmgr -n -P."""
    def run(argv, **kw):
        if fails:
            raise FileNotFoundError("sacctmgr")
        if "association" in argv:
            out = "".join(f"{a}|\n" for a in accounts)
        elif "user" in argv and "DefaultAccount" in " ".join(argv):
            out = f"{default}|\n" if default else ""
        else:
            out = ""
        return subprocess.CompletedProcess(argv, 0, out, "")
    return run


def test_the_login_name_is_used_when_it_is_an_account():
    got = account.resolve({"USER": "asha"}, run=fake_sacctmgr(["proj1", "asha"], default="proj1"))
    assert got[0] == "asha"


def test_the_default_account_is_used_when_the_login_name_is_not_one():
    got = account.resolve({"USER": "asha"}, run=fake_sacctmgr(["proj1", "proj2"], default="proj2"))
    assert got[0] == "proj2" and "default" in got[1]


def test_the_first_account_is_used_when_there_is_no_default():
    assert account.resolve({"USER": "asha"}, run=fake_sacctmgr(["projB", "projA"]))[0] == "projB"


def test_the_users_own_choice_always_wins():
    assert account.resolve({"USER": "asha", "SLURM_ACCOUNT": "mine"}, run=fake_sacctmgr(["proj1"]))[0] == "mine"


def test_without_slurm_the_login_name_is_used_as_before():
    assert account.resolve({"USER": "asha"}, run=fake_sacctmgr([], fails=True))[0] == "asha"
    assert account.resolve({"USER": "asha"}, run=fake_sacctmgr([]))[0] == "asha"


def test_explain_lists_the_accounts_and_says_how_to_choose():
    text = account.explain({"USER": "asha"}, run=fake_sacctmgr(["proj1", "proj2"], default="proj1"))
    assert "proj1" in text and "proj2" in text and "export SLURM_ACCOUNT" in text
    none = account.explain({"USER": "asha"}, run=fake_sacctmgr([]))
    assert "administrators" in none


def test_the_dashboard_asks_slurm_for_the_account(tmp_path, monkeypatch):
    from bhaskera.launcher import launch
    monkeypatch.setattr(account, "resolve", lambda env=None, user=None, run=None: ("proj9", "test"))
    (tmp_path / "submit.sh").write_text("#!/bin/bash\n")
    L = launch.Launcher(tmp_path, runs=lambda: [], env={"BHASKERA_DIR": "/x"})
    assert L._env["SLURM_ACCOUNT"] == "proj9"
    L2 = launch.Launcher(tmp_path, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "keep"})
    assert L2._env["SLURM_ACCOUNT"] == "keep"
