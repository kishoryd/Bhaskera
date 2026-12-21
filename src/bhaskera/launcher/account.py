"""Which Slurm account to charge a job to.

Slurm bills every job to an *account*. On some clusters the account is just your login name, on others it is a project or group name, and a
person can belong to several. ExaAI used to assume "account = login name", so users whose account has another name got
"Invalid account or account/partition combination" on their first job.

The account is now found in this order:

  1. SLURM_ACCOUNT, if you set it yourself (always wins)
  2. your login name, if Slurm lists it among your accounts
  3. your default account in Slurm
  4. the first account Slurm lists for you
  5. your login name, when Slurm cannot be asked (the old behaviour)

Used by submit.sh and by the dashboard:

    python -m bhaskera.launcher.account            # prints the account (a note on why goes to the error output)
    python -m bhaskera.launcher.account explain    # lists your accounts and says how to choose one
"""
from __future__ import annotations

import getpass
import os
import subprocess
import sys
from typing import Callable, Optional


def _ask_slurm(args: list[str], run: Callable = subprocess.run) -> str:
    """The output of a sacctmgr command, or an empty string when sacctmgr is missing, slow or fails."""
    try:
        done = run(["sacctmgr", "-n", "-P"] + args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def accounts_of(user: str, run: Callable = subprocess.run) -> tuple[list[str], str]:
    """(every account the user may use, the user's default account or "")."""
    listed = _ask_slurm(["show", "association", f"user={user}", "format=Account"], run)
    seen: list[str] = []
    for line in listed.splitlines():
        name = line.strip().split("|")[0].strip()
        if name and name not in seen:
            seen.append(name)
    default = _ask_slurm(["show", "user", user, "format=DefaultAccount"], run).strip().split("|")[0].strip()
    return seen, default


def resolve(env: Optional[dict] = None, user: Optional[str] = None, run: Callable = subprocess.run) -> tuple[str, str]:
    """(account, a short sentence saying where it came from)."""
    env = os.environ if env is None else env
    if env.get("SLURM_ACCOUNT"):
        return env["SLURM_ACCOUNT"], "from SLURM_ACCOUNT"
    user = user or env.get("USER") or getpass.getuser()
    accounts, default = accounts_of(user, run)
    if not accounts:
        return user, "Slurm did not list any account for you, so your login name is used"
    if user in accounts:
        return user, "your login name is one of your Slurm accounts"
    if default and default in accounts:
        return default, f"your login name is not a Slurm account here; using your default account ({default})"
    return accounts[0], f"your login name is not a Slurm account here; using the first one Slurm lists for you ({accounts[0]})"


def explain(env: Optional[dict] = None, user: Optional[str] = None, run: Callable = subprocess.run) -> str:
    """What to tell a user whose job was refused for its account."""
    env = os.environ if env is None else env
    user = user or env.get("USER") or getpass.getuser()
    accounts, default = accounts_of(user, run)
    used = env.get("SLURM_ACCOUNT") or resolve(env, user, run)[0]
    lines = [f"The job was charged to the Slurm account '{used}', and Slurm refused it."]
    if accounts:
        lines.append("Your Slurm accounts are: " + ", ".join(accounts) + (f"  (default: {default})" if default else ""))
        lines.append("Choose one and submit again:   export SLURM_ACCOUNT=<account>")
    else:
        lines.append(f"Slurm lists no account for the user '{user}'. Ask the cluster administrators to add you to a project or account.")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "explain":
        print(explain())
        return 0
    account, why = resolve()
    print(account)
    print(f"note: Slurm account {account}: {why}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
