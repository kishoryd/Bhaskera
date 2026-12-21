"""How much of your Slurm allocation is used and how much is left, for the ring on the dashboard.

Two sources, the first that answers wins:

* ``credits_command`` in the cluster profile: a command of the site's own (``{account}`` is replaced by the account). It prints
  JSON ``{"used": 120, "total": 1000, "unit": "GPU hours"}`` or three words ``120 1000 GPU-hours``.
* Slurm's own limit: ``sshare`` reports the account's ``GrpTRESMins`` (the allocation) and ``GrpTRESRaw`` (what was used against
  it), in minutes. GPU minutes are used when the limit has them, else billing units, else CPU minutes.

When neither gives a total, the page shows what was used (if known) and no ring.

    python -m bhaskera.launcher.credits           # what the page would show, for your account
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from typing import Callable, Optional

# Which TRES to show, best first, and its name on the page.
_KINDS = (("gres/gpu", "GPU hours"), ("billing", "billing hours"), ("cpu", "CPU hours"))


def parse_tres(text: str) -> dict:
    """``cpu=100,gres/gpu=20,mem=N`` -> {"cpu": 100.0, "gres/gpu": 20.0}; values that are not numbers are left out."""
    out = {}
    for part in (text or "").split(","):
        key, _, val = part.partition("=")
        try:
            out[key.strip()] = float(val)
        except ValueError:
            continue
    return out


def from_sshare(text: str) -> Optional[dict]:
    """From ``sshare -nP -A <account> -o Account,User,GrpTRESMins,GrpTRESRaw``: the account's own line (no user)."""
    rows = [l.split("|") for l in text.splitlines() if l.count("|") >= 3]
    acct = [r for r in rows if not r[1].strip()] or rows
    if not acct:
        return None
    limit, used = parse_tres(acct[0][2]), parse_tres(acct[0][3])
    for key, unit in _KINDS:
        if key in limit:
            return {"used": round(used.get(key, 0.0) / 60, 1), "total": round(limit[key] / 60, 1), "unit": unit, "source": "slurm"}
    for key, unit in _KINDS:                       # no limit: say what was used, without a ring
        if used.get(key):
            return {"used": round(used[key] / 60, 1), "total": None, "unit": unit, "source": "slurm"}
    return None


def from_command_output(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        d = json.loads(text)
        used, total = float(d["used"]), (float(d["total"]) if d.get("total") not in (None, "") else None)
        return {"used": used, "total": total, "unit": str(d.get("unit") or "hours"), "source": "site"}
    except (ValueError, KeyError, TypeError):
        pass
    words = text.split()
    try:
        return {"used": float(words[0]), "total": float(words[1]), "unit": " ".join(words[2:]).replace("-", " ") or "hours", "source": "site"}
    except (ValueError, IndexError):
        return None


def status(account: str, command: str = "", run: Callable = subprocess.run) -> dict:
    """{"account", "used", "total", "free", "unit", "source"}; {"account", "error"} when nothing answered."""
    out = None
    try:
        if command:
            cmd = command.replace("{account}", shlex.quote(account))
            out = from_command_output(run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout)
        if out is None:
            text = run(["sshare", "-nP", "-A", account, "-o", "Account,User,GrpTRESMins,GrpTRESRaw"],
                       capture_output=True, text=True, timeout=30).stdout
            out = from_sshare(text)
    except (OSError, subprocess.SubprocessError):
        out = None
    if out is None:
        return {"account": account, "error": "no allocation is reported for this account"}
    out["account"] = account
    out["free"] = round(max(0.0, out["total"] - out["used"]), 1) if out.get("total") else None
    return out


def current(run: Callable = subprocess.run) -> dict:
    from . import account, cluster_profile
    acct, _why = account.resolve(run=run)
    return status(acct, cluster_profile.current().credits_command, run)


def main(argv: Optional[list] = None) -> int:
    print(json.dumps(current(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
