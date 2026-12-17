"""Say in plain words why a job failed, and on which node.

Reads the job log after a failed run and prints what went wrong, the node it happened on and what to do.
Faults that point at the hardware of a node (a missing GPU, memory errors) also put that node on the list
of faulty nodes (``bad_nodes``), so the next job keeps away from it.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import bad_nodes


@dataclass
class Finding:
    kind: str
    title: str
    hint: str
    hardware: bool                 # a fault of the node itself, not of the recipe
    host: Optional[str] = None
    line_no: int = 0               # where in the log it was seen (1-based), so the reader can check it
    evidence: str = ""             # that log line, trimmed


# (kind, regex, title, hint, hardware)
_PATTERNS = [
    ("gpu-missing", r"invalid device ordinal", "a GPU of the node is missing or not usable",
     "The node is faulty. Resubmit; the node is now skipped.", True),
    ("gpu-error", r"CUDA error: (unspecified launch failure|an illegal memory access|uncorrectable ECC|device-side assert)|"
                  r"\bXid\b|uncorrectable ECC", "a GPU reported a hardware error",
     "If it repeats on the same node, that node is faulty. Resubmit; the node is now skipped.", True),
    ("gpu-oom", r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError", "a GPU ran out of memory",
     "Lower training.batch_size (or raise grad_accum), shorten data.seq_len, or use more nodes.", False),
    ("host-oom", r"oom_kill|Out of memory: Killed|Detected \d+ oom_kill|Cannot allocate memory", "a node ran out of host memory",
     "Request more host memory: the GPU partitions give only 20 GB per node by default; submit.sh asks for 170 GB.", False),
    ("disk", r"No space left on device|Disk quota exceeded", "a disk is full",
     "Free space in /scratch (checkpoints, caches) or in /tmp, then resubmit.", False),
    ("network", r"NCCL (error|WARN.*(timeout|unhandled system error|Connection reset))|ncclUnhandledCudaError|"
                r"ncclSystemError|Socket Timeout|Watchdog caught collective operation timeout", "the nodes could not talk to each other",
     "Resubmit. If it repeats, a node's network is faulty: run the job with BHASKERA_EXCLUDE set to the node named.", True),
    ("c-headers", r"fatal error: stdlib\.h: No such file",
     "the GPU kernels (Triton, used by Liger) could not be compiled: the node has no C headers",
     "Not a fault of the node. The install needs its copy of the C headers (slurm/install-c-headers.sh, run by the central update), "
     "or set model.use_liger_kernel: false in the recipe.", False),
    ("ray-auth", r"InvalidAuthToken", "Ray could not start across the nodes (authentication token)",
     "The installed Ray or grpcio differs from the tested versions; use the central module or the lock file.", False),
    ("time-limit", r"DUE TO TIME LIMIT|TimeLimit", "the job reached its time limit",
     "Resubmit with the same checkpoint folder to continue, or ask for more hours.", False),
    ("node-failure", r"NODE_FAIL|node failure|Node failure", "Slurm reported a node failure",
     "Resubmit; if it repeats, tell the cluster staff which node it was.", True),
    ("offline-data", r"Couldn't reach '[^']+' on the Hub \(OfflineModeIsEnabled\)|OfflineModeIsEnabled",
     "data the job needs is not downloaded, and the compute nodes have no internet",
     "For a benchmark, download its test data once on a login node with internet: "
     "python -m bhaskera.launcher.evaluate prepare --tasks <names>. The page does this by itself when you start a benchmark there.", False),
    ("remote-code", r"contains custom code which must be executed", "the model brings its own code and was loaded without allowing it",
     "Update ExaAI: models with their own code (auto_map in config.json) are now loaded with trust_remote_code.", False),
]


def _host_of(line: str, ip_map: dict[str, str]) -> Optional[str]:
    m = re.search(r"\bip=(\d+\.\d+\.\d+\.\d+)", line)
    if m and m.group(1) in ip_map:
        return ip_map[m.group(1)]
    m = re.search(r"srun: error: ([\w.-]+): task", line)          # Slurm names the node whose task failed
    if m:
        return m.group(1)
    for host in set(ip_map.values()):                              # or a node of this job named in the line
        if re.search(rf"(?<![\w.-]){re.escape(host)}(?![\w.-])", line):
            return host
    return None


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _clean(line: str, width: int = 200) -> str:
    line = _ANSI.sub("", line).replace("\r", " ").strip()
    return line if len(line) <= width else line[:width - 1] + "…"


def outcome(text: str) -> dict:
    """How the job ended, as far as the log tells: finished, stopped by the node check, cancelled, or failed."""
    lines = text.splitlines()
    rc = None
    for i, line in enumerate(lines, 1):
        m = re.search(r"=== training exit code: (-?\d+) ===", line)
        if m:
            rc = int(m.group(1))
    for i, line in enumerate(lines, 1):
        if re.search(r"CANCELLED AT \S+ DUE TO TIME LIMIT", line, re.I):
            break                                  # a time limit is a failure cause, reported by the patterns
        m = re.search(r"CANCELLED AT (\S+)", line)
        if m:
            return {"state": "cancelled", "line_no": i, "evidence": _clean(line),
                    "text": f"The job was cancelled at {m.group(1).replace('T', ' ')} (by Cancel on the page or scancel), not by an error."}
    if "=== node check ===" in text and "=== stopped before training" in text:
        probs = [(i, _clean(l)) for i, l in enumerate(lines, 1) if "PROBLEM:" in l]
        return {"state": "node-check", "problems": probs,
                "text": "The node check stopped the job before training: a node was not fit to run it. "
                        "The node is remembered and skipped next time; resubmit the job."}
    if rc == 0:
        return {"state": "finished", "text": "The job finished normally (training exit code 0). Nothing to diagnose."}
    return {"state": "failed", "rc": rc}


def first_error(text: str) -> Optional[tuple[int, str]]:
    """The first line that looks like a real error (warnings left out), so a reader knows where to start."""
    rx = re.compile(r"Traceback \(most recent call last\)|\b\w*(Error|Exception)\b:|^error:|\berror: |Fatal|FAILED", re.I)
    for i, line in enumerate(text.splitlines(), 1):
        if rx.search(line) and not re.search(r"warning|\[W\d{4}", line, re.I):
            return i, _clean(line)
    return None


def diagnose(text: str, ip_map: Optional[dict[str, str]] = None) -> list[Finding]:
    """The problems found in a job log, each with the node it happened on when that can be told."""
    ip_map = ip_map or {}
    found: dict[tuple[str, Optional[str]], Finding] = {}
    for n, line in enumerate(text.splitlines(), 1):
        for kind, rx, title, hint, hardware in _PATTERNS:
            if re.search(rx, line):
                host = _host_of(line, ip_map)
                found.setdefault((kind, host), Finding(kind, title, hint, hardware, host, n, _clean(line)))
    # one finding per kind without a node is dropped when the same kind was found with a node
    named = {k for (k, h) in found if h}
    return [f for (k, h), f in found.items() if h or k not in named]


def report(findings: list[Finding], text: str = "", end: Optional[dict] = None) -> str:
    end = end or {"state": "failed"}
    if end["state"] == "finished":
        return "=== how the job ended ===\n  " + end["text"]
    if end["state"] == "cancelled":
        return f"=== how the job ended ===\n  {end['text']}\n    log line {end['line_no']}: {end['evidence']}"
    if end["state"] == "node-check":
        out = ["=== how the job ended ===", "  " + end["text"]]
        out += [f"    log line {i}: {l}" for i, l in end["problems"]]
        return "\n".join(out)
    if not findings:
        out = ["=== why the job failed ===", "  No known cause found in the log."]
        fe = first_error(text) if text else None
        if fe:
            out.append(f"  The first error is at log line {fe[0]}: {fe[1]}")
        out.append("  If it stopped on one node while others kept going, the node may be faulty: resubmit once.")
        return "\n".join(out)
    lines = ["=== why the job failed ==="]
    for f in findings:
        where = f" on {f.host}" if f.host else ""
        lines.append(f"  - {f.title}{where}")
        lines.append(f"    {f.hint}")
        if f.line_no:
            lines.append(f"    log line {f.line_no}: {f.evidence}")
    return "\n".join(lines)


def as_dict(text: str, ip_map: Optional[dict[str, str]] = None) -> dict:
    """The whole answer as plain data: how the job ended, each cause with its log line, and the first error when no cause is known."""
    end = outcome(text)
    findings = diagnose(text, ip_map) if end["state"] == "failed" else []
    fe = first_error(text) if end["state"] == "failed" and not findings else None
    return {"end": end, "findings": [f.__dict__ for f in findings],
            "first_error": {"line_no": fe[0], "text": fe[1]} if fe else None}


def main() -> None:
    p = argparse.ArgumentParser(prog="bhaskera-diagnose", description="Explain why an ExaAI job failed.")
    p.add_argument("log", help="the job log file")
    p.add_argument("--map", help="JSON file {infiniband address: node}, written by the node check")
    p.add_argument("--no-remember", action="store_true", help="do not put faulty nodes on the list")
    p.add_argument("--json", action="store_true", help="print the result as JSON (how the job ended, each cause with its log line)")
    args = p.parse_args()
    ip_map = {}
    if args.map:
        try:
            ip_map = json.load(open(args.map))
        except (OSError, ValueError):
            pass
    try:
        text = Path(args.log).read_text(errors="replace")
    except OSError as e:
        print(f"cannot read {args.log}: {e}")
        return
    end = outcome(text)
    findings = diagnose(text, ip_map) if end["state"] == "failed" else []
    if args.json:
        print(json.dumps(as_dict(text, ip_map), indent=1))
    else:
        print(report(findings, text, end))
    if not args.no_remember:
        for f in findings:
            if f.hardware and f.host:
                bad_nodes.add(f.host, f.title)


if __name__ == "__main__":
    main()
