"""Look at, clean and split a training file before it is tokenised.

    python -m bhaskera.launcher.data_tools inspect train.jsonl --format chatml --seq-len 4096 [--tokenizer <model folder>]
    python -m bhaskera.launcher.data_tools clean   raw.parquet clean.jsonl --format chatml --mask-pii --max-tokens 4096
    python -m bhaskera.launcher.data_tools dedupe  train.jsonl clean.jsonl --format chatml
    python -m bhaskera.launcher.data_tools filter  train.jsonl kept.jsonl --format chatml --tokenizer <folder> --min-tokens 8 --max-tokens 4096
    python -m bhaskera.launcher.data_tools split   clean.jsonl --val-fraction 0.02 --test-fraction 0.02 --seed 0
    python -m bhaskera.launcher.data_tools convert data.csv.gz data.jsonl

Every tool reads every file type the trainer reads: JSONL, JSON, CSV, TSV, Parquet, Arrow, plain text (``--format text``),
each also as ``.gz``, and a folder or glob of them (see ``rows_io``). Output is always JSONL, which the trainer reads too.
``clean`` is the one-step version: it repairs the text (control characters, odd Unicode, stray spaces), drops rows that are
unreadable, empty, without a reply, damaged (encoding errors) or outside the length limits, removes duplicates, and with
``--mask-pii`` replaces e-mail addresses, phone numbers, card numbers, IP addresses and secret keys by placeholders.

``inspect`` reports the size and shape of the data and the problems that waste GPU time: rows that cannot be read,
rows with nothing to learn from, exact duplicates, and rows longer than ``--seq-len`` (they are cut off). Lengths are
exact with ``--tokenizer`` and a rough estimate (four characters per token) without it. Everything runs on a login
node and needs nothing but this package.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

from bhaskera.launcher import rows_io

APPROX_CHARS_PER_TOKEN = 4


def read_rows(path: str | Path, text_split: str = "paragraphs") -> Iterator[tuple[int, Optional[dict], str]]:
    """(number, row or None when the record cannot be read, the row as a JSON line) for every record of any supported file type.

    A plain ``.jsonl`` file keeps its line numbers (blank lines count); other types number their records."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() in (".jsonl", ".ndjson") or (p.is_file() and rows_io.kind_of(p.name) == "" ):
        yield from _read_jsonl(p)
        return
    yield from rows_io.iter_rows(path, text_split)


def _read_jsonl(path: Path) -> Iterator[tuple[int, Optional[dict], str]]:
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            yield number, row if isinstance(row, dict) else None, line.rstrip("\n")


def render(row: dict, fmt: str, tokenizer: Any = None) -> str:
    """The text the trainer would see for this row."""
    if fmt == "text":
        return str(row.get("text", ""))
    from bhaskera.data.formats import render_with_format
    return render_with_format(fmt, row, tokenizer, {})


def token_count(text: str, tokenizer: Any = None) -> int:
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return max(1, round(len(text) / APPROX_CHARS_PER_TOKEN)) if text else 0


def normalise(text: str) -> str:
    """Two rows that differ only in case or spacing count as the same."""
    return re.sub(r"\s+", " ", text).strip().lower()


def has_answer(row: dict, fmt: str) -> bool:
    """Whether the row contains a reply to learn from (an assistant message, an output, a gpt turn)."""
    if fmt == "text":
        return bool(str(row.get("text", "")).strip())
    if fmt in ("chatml", "tool_calling") or (fmt == "reasoning" and row.get("messages") is not None):
        return any(isinstance(m, dict) and m.get("role") == "assistant" and
                   (str(m.get("content") or "").strip() or m.get("tool_calls") or m.get("reasoning_content"))
                   for m in row.get("messages") or [])
    if fmt == "alpaca":
        return bool(str(row.get("output", "")).strip())
    if fmt == "sharegpt":
        return any(isinstance(m, dict) and m.get("from") in ("gpt", "assistant") and str(m.get("value", "")).strip()
                   for m in row.get("conversations") or [])
    if fmt == "prompt_completion":
        return bool(str(row.get("completion", "")).strip())
    if fmt in ("dolly", "scored_response", "reasoning"):
        return bool(str(row.get("response", row.get("answer", ""))).strip())
    if fmt == "qa":
        return bool(str(row.get("answer", "")).strip())
    return True


def _percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0


def inspect(path: str, fmt: str, tokenizer: Any = None, seq_len: int = 0, preview: int = 0, text_split: str = "paragraphs") -> dict:
    """Facts about the file: counts, length statistics, problems, and a few rendered examples."""
    total = unreadable = empty = no_answer = duplicates = over = 0
    lengths: list[int] = []
    seen: set[str] = set()
    examples: list[str] = []
    bad_lines: list[int] = []
    for number, row, _raw in read_rows(path, text_split):
        total += 1
        if row is None:
            unreadable += 1
            bad_lines.append(number)
            continue
        text = render(row, fmt, tokenizer)
        if not text.strip():
            empty += 1
            continue
        if not has_answer(row, fmt):
            no_answer += 1
        digest = hashlib.sha1(normalise(text).encode()).hexdigest()
        if digest in seen:
            duplicates += 1
        seen.add(digest)
        n = token_count(text, tokenizer)
        lengths.append(n)
        if seq_len and n > seq_len:
            over += 1
        if len(examples) < preview:
            examples.append(text if len(text) <= 700 else text[:700] + " ...")
    usable = len(lengths)
    return {
        "rows": total, "usable": usable, "unreadable": unreadable, "empty": empty, "no_answer": no_answer,
        "duplicates": duplicates, "over_seq_len": over, "seq_len": seq_len, "exact_tokens": tokenizer is not None,
        "tokens_total": sum(lengths),
        "length": {"min": min(lengths, default=0), "mean": round(statistics.mean(lengths)) if lengths else 0,
                   "median": round(statistics.median(lengths)) if lengths else 0,
                   "p95": _percentile(lengths, 0.95), "max": max(lengths, default=0)},
        "bad_lines": bad_lines[:10], "examples": examples,
    }


def report(stats: dict) -> str:
    def pct(n: int) -> str:
        return f"{100 * n / stats['rows']:.1f}%" if stats["rows"] else "0%"
    L = stats["length"]
    unit = "tokens" if stats["exact_tokens"] else "tokens (estimate: 4 characters each; give --tokenizer for exact)"
    lines = [f"rows            {stats['rows']:,}   usable {stats['usable']:,}",
             f"length ({unit})",
             f"                min {L['min']:,}   median {L['median']:,}   mean {L['mean']:,}   p95 {L['p95']:,}   max {L['max']:,}",
             f"total           {stats['tokens_total']:,} tokens"]
    problems = []
    if stats["unreadable"]:
        problems.append(f"{stats['unreadable']:,} lines are not a JSON object ({pct(stats['unreadable'])}); first lines: {stats['bad_lines']}")
    if stats["empty"]:
        problems.append(f"{stats['empty']:,} rows give no text ({pct(stats['empty'])}): wrong --format, or empty rows")
    if stats["no_answer"]:
        problems.append(f"{stats['no_answer']:,} rows have no reply to learn from ({pct(stats['no_answer'])})")
    if stats["duplicates"]:
        problems.append(f"{stats['duplicates']:,} rows repeat an earlier row ({pct(stats['duplicates'])}); `dedupe` removes them")
    if stats["seq_len"] and stats["over_seq_len"]:
        problems.append(f"{stats['over_seq_len']:,} rows are longer than seq_len {stats['seq_len']:,} and will be cut off "
                        f"({pct(stats['over_seq_len'])}); `filter --max-tokens` removes them")
    lines.append("problems        " + ("none found" if not problems else "\n                ".join(problems)))
    for i, text in enumerate(stats["examples"], start=1):
        lines.append(f"\n--- example {i} ---\n{text}")
    return "\n".join(lines)


def dedupe(src: str, dst: str, fmt: str) -> dict:
    """Write the file without rows that repeat an earlier row (ignoring case and spacing). Unreadable lines are dropped."""
    seen: set[str] = set()
    kept = dropped = unreadable = 0
    with open(dst, "w", encoding="utf-8") as out:
        for _n, row, raw in read_rows(src):
            if row is None:
                unreadable += 1
                continue
            digest = hashlib.sha1(normalise(render(row, fmt)).encode()).hexdigest()
            if digest in seen:
                dropped += 1
                continue
            seen.add(digest)
            out.write(raw + "\n")
            kept += 1
    return {"kept": kept, "removed_duplicates": dropped, "removed_unreadable": unreadable}


def filter_rows(src: str, dst: str, fmt: str, tokenizer: Any = None, min_tokens: int = 0, max_tokens: int = 0,
                require_answer: bool = True) -> dict:
    """Keep rows with a reply and a length inside the limits."""
    kept = short = long = no_answer = 0
    with open(dst, "w", encoding="utf-8") as out:
        for _n, row, raw in read_rows(src):
            if row is None:
                continue
            if require_answer and not has_answer(row, fmt):
                no_answer += 1
                continue
            n = token_count(render(row, fmt, tokenizer), tokenizer)
            if min_tokens and n < min_tokens:
                short += 1
            elif max_tokens and n > max_tokens:
                long += 1
            else:
                out.write(raw + "\n")
                kept += 1
    return {"kept": kept, "too_short": short, "too_long": long, "no_answer": no_answer}


def split(src: str, train_out: str, val_out: str, val_fraction: float = 0.02, seed: int = 0,
          test_out: Optional[str] = None, test_fraction: float = 0.0) -> dict:
    """A repeatable random split into a training, a validation and (with test_out) a test file.

    The test file is held out: nothing in training reads it, so a score on it is a fair check of the finished model."""
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    if test_fraction < 0 or test_fraction >= 1 or (test_fraction > 0 and not test_out):
        raise ValueError("--test-fraction must be 0 (no test file) or between 0 and 1")
    if val_fraction + test_fraction >= 1:
        raise ValueError("the validation and test shares together must leave rows for training")
    rng = random.Random(seed)
    counts = {"train": 0, "validation": 0, "test": 0}
    with contextlib.ExitStack() as stack:
        t = stack.enter_context(open(train_out, "w", encoding="utf-8"))
        v = stack.enter_context(open(val_out, "w", encoding="utf-8"))
        x = stack.enter_context(open(test_out, "w", encoding="utf-8")) if test_fraction > 0 else None
        for _n, row, raw in read_rows(src):
            if row is None:
                continue
            r = rng.random()
            if r < val_fraction:
                v.write(raw + "\n")
                counts["validation"] += 1
            elif x is not None and r < val_fraction + test_fraction:
                x.write(raw + "\n")
                counts["test"] += 1
            else:
                t.write(raw + "\n")
                counts["train"] += 1
    if test_fraction <= 0:
        counts.pop("test")
    return counts


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u2060\ufeff]")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b")
_IPV4 = re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\.?\d)")
_CARD = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}(?:[ -]?\(?\d{2,5}\)?){2,5}|\(\d{2,4}\)[ -]?\d{3,4}[ -]\d{3,4}|\d{3}[ -]\d{3}[ -]\d{4})(?!\w|\.\d)")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


_BEARER = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/-]{16,}=*")
_KEYVAL = re.compile(r"(?i)\b(password|passwd|pwd|passphrase|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key)(\s*[:=]\s*)(\"[^\"\n]{1,200}\"|'[^'\n]{1,200}'|[^\s,;]{1,200})")
_IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){1,7}(?::|(?::[0-9A-Fa-f]{1,4}){1,7}|[0-9A-Fa-f]{1,4})(?![\w:])")
_AADHAAR = re.compile(r"(?<![\w-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\w-])")
_SSN = re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
_MOBILE_IN = re.compile(r"(?<![\w+.])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![\w.]|\.\d)")
_PHONE_DOTS = re.compile(r"(?<![\w.])\(?\d{3}\)?\.\d{3}\.\d{4}(?![\w.]|\.\d)")

_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
               [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1], [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
               [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
               [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1], [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def _is_aadhaar(text: str) -> bool:
    """Aadhaar numbers carry a Verhoeff check digit: random 12-digit numbers pass only 1 time in 10."""
    digits = [int(c) for c in text if c.isdigit()]
    if len(digits) != 12:
        return False
    c = 0
    for i, d in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][d]]
    return c == 0


def _is_ipv6(text: str) -> bool:
    """Not a time (12:30:45) or a C++ scope (a::b): eight groups, or a '::' with at least three groups, with at least one hex letter or a 4-digit group."""
    groups = [g for g in text.split(":") if g]
    if not ("::" in text and len(groups) >= 2) and len(groups) != 8:
        return False
    return any(len(g) == 4 or any(ch in "abcdefABCDEF" for ch in g) for g in groups) or text in ("::1",)


_CARD_PREFIX = re.compile(r"^(?:4|5[1-5]|2[2-7]|3[47]|35|6(?:011|5|4[4-9]))")      # Visa, Mastercard, Amex, JCB, Discover: not ISBNs (978/979) or order numbers


def _is_card(s: str) -> bool:
    digits = re.sub(r"\D", "", s)
    return 13 <= len(digits) <= 19 and bool(_CARD_PREFIX.match(digits)) and _luhn(digits)


def mask_pii(text: str, counts: Optional[dict] = None) -> str:
    """Replace e-mail addresses, secret keys and tokens (also ``password=...``, ``Bearer ...``), card numbers (Luhn), Aadhaar numbers (Verhoeff), US social security
    numbers, IPv4 and IPv6 addresses and phone numbers (international, US, and Indian mobiles) by placeholders. Patterns, not understanding: names and
    street addresses are not found, and a version number such as 1.22.15.159 still looks like an IP address."""
    def note(name: str) -> None:
        if counts is not None:
            counts[name] = counts.get(name, 0) + 1

    def sub(pattern, label, text, check=None):
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            note(label)
            return f"[{label}]"
        return pattern.sub(repl, text)

    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_SECRET, "SECRET", text)

    def keep_key(pattern, text, label):                  # "password: hunter2" -> "password: [SECRET]"; "Bearer abc..." -> "Bearer [SECRET]"
        def repl(m):
            note(label)
            return m.group(1) + (m.group(2) if m.re is _KEYVAL else " ") + f"[{label}]"
        return pattern.sub(repl, text)

    text = keep_key(_BEARER, text, "SECRET")
    text = keep_key(_KEYVAL, text, "SECRET")
    text = sub(_CARD, "CARD", text, check=_is_card)
    text = sub(_AADHAAR, "AADHAAR", text, check=_is_aadhaar)
    text = sub(_SSN, "SSN", text)
    text = sub(_IPV6, "IP", text, check=_is_ipv6)
    text = sub(_IPV4, "IP", text)
    text = sub(_PHONE, "PHONE", text)
    text = sub(_PHONE_DOTS, "PHONE", text)
    text = sub(_MOBILE_IN, "PHONE", text)
    return text


def clean_text(text: str) -> str:
    """Unicode in its composed form, no control or zero-width characters (except the two joiners, which Indian scripts
    are written with), no spaces at the ends of lines, no runs of blank lines."""
    import unicodedata
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _CONTROL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _walk(value: Any, fn) -> Any:
    """``fn`` applied to every string inside a row (keys are left alone)."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_walk(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _walk(v, fn) for k, v in value.items()}
    return value


def damaged(text: str, limit: float = 0.02) -> bool:
    """More than ``limit`` of the characters are the Unicode replacement character: the text was decoded wrongly."""
    return bool(text) and text.count("\ufffd") / len(text) > limit


def clean(src: str, dst: str, fmt: str, tokenizer: Any = None, min_tokens: int = 0, max_tokens: int = 0, mask: bool = False,
          require_answer: bool = True, dedupe_rows: bool = True, text_split: str = "paragraphs") -> dict:
    """One pass over any file type: repair the text, drop what cannot be trained on, remove duplicates, optionally mask personal data.
    The result is a JSONL file; the counts say what was dropped and why."""
    counts = {"read": 0, "kept": 0, "unreadable": 0, "empty": 0, "no_answer": 0, "damaged": 0, "too_short": 0, "too_long": 0,
              "duplicates": 0, "masked": {}}
    seen: set[str] = set()
    pii: dict = counts["masked"]
    with open(dst, "w", encoding="utf-8") as out:
        for _n, row, _raw in read_rows(src, text_split):
            counts["read"] += 1
            if row is None:
                counts["unreadable"] += 1
                continue
            row = _walk(row, clean_text)
            if mask:
                row = _walk(row, lambda t: mask_pii(t, pii))
            text = render(row, fmt, tokenizer)
            if not text.strip():
                counts["empty"] += 1
                continue
            if damaged(text):
                counts["damaged"] += 1
                continue
            if require_answer and not has_answer(row, fmt):
                counts["no_answer"] += 1
                continue
            n = token_count(text, tokenizer)
            if min_tokens and n < min_tokens:
                counts["too_short"] += 1
                continue
            if max_tokens and n > max_tokens:
                counts["too_long"] += 1
                continue
            if dedupe_rows:
                digest = hashlib.sha1(normalise(text).encode()).hexdigest()
                if digest in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(digest)
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            counts["kept"] += 1
    return counts


def convert(src: str, dst: str, text_split: str = "paragraphs") -> dict:
    """Any supported file type (or a folder of them) into one JSONL file."""
    rows = bad = 0
    with open(dst, "w", encoding="utf-8") as out:
        for _n, row, _raw in read_rows(src, text_split):
            if row is None:
                bad += 1
                continue
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            rows += 1
    return {"rows": rows, "unreadable": bad}


def clean_report(c: dict) -> str:
    dropped = [f"{c[k]:,} {label}" for k, label in (("unreadable", "unreadable"), ("empty", "empty"), ("damaged", "with encoding damage"),
               ("no_answer", "without a reply"), ("too_short", "too short"), ("too_long", "too long"), ("duplicates", "duplicates")) if c[k]]
    lines = [f"read {c['read']:,} rows, kept {c['kept']:,}" + ("; dropped " + ", ".join(dropped) if dropped else "; nothing dropped")]
    if c["masked"]:
        lines.append("masked " + ", ".join(f"{n:,} {k.lower()}" for k, n in sorted(c["masked"].items())))
    return "\n".join(lines)


def _tokenizer(path: Optional[str]) -> Any:
    if not path:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=False)


def mix_command(folders: list[str]) -> int:
    from bhaskera import datamix
    rows = []
    for f in folders:
        path, eq, weight = f.rpartition("=")
        rows.append({"path": str(Path(path if eq else f).expanduser().resolve()), **({"weight": weight} if eq else {})})
    try:
        mix = datamix.entries(rows)
        datamix.check_together([m["path"] for m in mix])
        steps = datamix.plan(mix)
    except (datamix.MixError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n".join(datamix.describe(steps)))
    for s in steps:
        if s["times"] > datamix.REPEAT_NOTE:
            print(f"note: {Path(s['path']).name} is read {s['times']:.0f} times an epoch; the model may learn it by heart. Lower its weight or add data.")
    print("\nIn the recipe, instead of data.tokenized_path:\n\ndata:\n  mix:")
    for m in mix:
        print(f"    - {{path: {json.dumps(m['path'])}" + (f", weight: {m['weight']:g}" if m["weight"] is not None else "") + "}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="bhaskera-data", description="Inspect, clean, convert and split a training file of any type (JSONL, JSON, CSV, TSV, Parquet, Arrow, text; .gz too).")
    sub = p.add_subparsers(dest="action", required=True)

    def common(sp, out: bool = True):
        sp.add_argument("input", help="data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz)")
        if out:
            sp.add_argument("output", help="file to write (JSONL)")
        sp.add_argument("--format", default="chatml", help="chatml (default), alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning, or text (plain text)")
        sp.add_argument("--text-split", default="paragraphs", choices=rows_io.TEXT_SPLITS, help="plain text files: one row per paragraph (default), line or file")
        sp.add_argument("--tokenizer", help="model folder: exact token counts")

    i = sub.add_parser("inspect")
    common(i, out=False)
    i.add_argument("--seq-len", type=int, default=0, help="flag rows longer than this many tokens (0: do not check)")
    i.add_argument("--preview", type=int, default=0, help="show this many rendered rows")
    c = sub.add_parser("clean", help="repair, filter, deduplicate and optionally mask personal data in one pass")
    common(c)
    c.add_argument("--min-tokens", type=int, default=0, help="drop rows shorter than this (0: no limit)")
    c.add_argument("--max-tokens", type=int, default=0, help="drop rows longer than this (0: no limit)")
    c.add_argument("--mask-pii", action="store_true", help="replace e-mail addresses, phone numbers, card numbers, IP addresses and secret keys")
    c.add_argument("--keep-without-answer", action="store_true", help="keep rows that have no assistant reply")
    c.add_argument("--keep-duplicates", action="store_true", help="keep repeated rows")
    c.add_argument("--register", metavar="NAME", help="register the cleaned file as a dataset under this name (its next version if the name exists)")
    mx = sub.add_parser("mix", help="what training on several tokenised folders at once would read, and the lines for the recipe")
    mx.add_argument("folders", nargs="+", metavar="FOLDER[=WEIGHT]", help="tokenised training folders; give every one a weight, or none")
    cv = sub.add_parser("convert", help="any file type into one JSONL file")
    cv.add_argument("input", help="data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz)")
    cv.add_argument("output", help="file to write (JSONL)")
    cv.add_argument("--text-split", default="paragraphs", choices=rows_io.TEXT_SPLITS, help="plain text files: one row per paragraph (default), line or file")
    common(sub.add_parser("dedupe"))
    f = sub.add_parser("filter")
    common(f)
    f.add_argument("--min-tokens", type=int, default=0, help="drop rows shorter than this (0: no limit)")
    f.add_argument("--max-tokens", type=int, default=0, help="drop rows longer than this (0: no limit)")
    f.add_argument("--keep-without-answer", action="store_true", help="keep rows that have no assistant reply")
    s = sub.add_parser("split")
    s.add_argument("input", help="data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz)")
    s.add_argument("--val-fraction", type=float, default=0.02, help="share of rows for the validation file (default 0.02)")
    s.add_argument("--seed", type=int, default=0, help="random seed for the split")
    s.add_argument("--train-out", help="training file (default <input>.train.jsonl)")
    s.add_argument("--val-out", help="validation file (default <input>.val.jsonl)")
    s.add_argument("--test-fraction", type=float, default=0.02, help="share of rows held out for the test file (default 0.02; 0: no test file)")
    s.add_argument("--test-out", help="test file (default <input>.test.jsonl)")
    s.add_argument("--register", metavar="NAME", help="register the three files as a dataset under this name (its next version if the name exists)")
    args = p.parse_args(argv)
    if args.action == "mix":
        return mix_command(args.folders)

    try:
        for attr in ("output", "train_out", "val_out", "test_out"):          # the folder of an output file is made when it is missing
            if getattr(args, attr, None):
                Path(getattr(args, attr)).expanduser().parent.mkdir(parents=True, exist_ok=True)
        return _run(args)
    except (rows_io.RowsError, OSError, ValueError) as e:
        print(f"error: {e}")
        return 1


def _layout_hint(path: str):
    """The layout the first readable row looks like, or None."""
    try:
        from bhaskera.dataversions import guess_layout
        for _n, row, _raw in read_rows(path):
            if row is not None:
                return guess_layout(row)
    except Exception:
        return None
    return None


def _run(args) -> int:
    if args.action == "clean":
        r = clean(args.input, args.output, args.format, _tokenizer(args.tokenizer), args.min_tokens, args.max_tokens, args.mask_pii,
                  not args.keep_without_answer, not args.keep_duplicates, args.text_split)
        print(clean_report(r) + f" -> {args.output}")
        if r["read"] and not r["kept"]:
            hint = _layout_hint(args.input)
            print(f"error: no row was kept, so the layout {args.format} probably does not match this data"
                  + (f": its rows look like {hint}. Run it again with that layout." if hint and hint != args.format else "."))
            return 1
        if getattr(args, "register", None):
            from bhaskera import dataversions
            try:
                v = dataversions.add(args.register, str(Path(args.output).expanduser().resolve()),
                                     f"Cleaned from {args.input} (layout {args.format}{', personal data masked' if args.mask_pii else ''})",
                                     {"type": "cleaned", "from": str(args.input), "path": str(Path(args.output).expanduser().resolve())})
                print(f"registered as {args.register} v{v['version']}" + ("" if v.get("new", True) else " (the same rows as before)"))
            except dataversions.DataError as e:
                print(f"warning: the cleaned file was written but not registered: {e}")
    elif args.action == "convert":
        r = convert(args.input, args.output, args.text_split)
        print(f"{r['rows']:,} rows" + (f" ({r['unreadable']:,} unreadable skipped)" if r["unreadable"] else "") + f" -> {args.output}")
    elif args.action == "inspect":
        print(report(inspect(args.input, args.format, _tokenizer(args.tokenizer), args.seq_len, args.preview, args.text_split)))
    elif args.action == "dedupe":
        r = dedupe(args.input, args.output, args.format)
        print(f"kept {r['kept']:,} rows; removed {r['removed_duplicates']:,} duplicates and {r['removed_unreadable']:,} unreadable lines -> {args.output}")
    elif args.action == "filter":
        r = filter_rows(args.input, args.output, args.format, _tokenizer(args.tokenizer), args.min_tokens, args.max_tokens,
                        require_answer=not args.keep_without_answer)
        print(f"kept {r['kept']:,} rows; dropped {r['too_short']:,} too short, {r['too_long']:,} too long, "
              f"{r['no_answer']:,} without a reply -> {args.output}")
    else:
        stem = Path(args.input)
        train_out = args.train_out or str(stem.with_name(stem.stem + ".train.jsonl"))
        val_out = args.val_out or str(stem.with_name(stem.stem + ".val.jsonl"))
        test_out = (args.test_out or str(stem.with_name(stem.stem + ".test.jsonl"))) if args.test_fraction > 0 else None
        try:
            from bhaskera import dataparts
            if dataparts.is_class_folder(args.input):            # pictures in one folder per class: lists of paths and labels
                if not 0 < args.val_fraction < 1 or not 0 <= args.test_fraction < 1 or args.val_fraction + args.test_fraction >= 1:
                    raise ValueError("the validation and test shares are between 0 and 1 and leave pictures for training")
                r = dataparts.split_pictures(args.input, train_out, val_out, test_out, args.val_fraction, args.test_fraction, args.seed)
            else:
                r = split(args.input, train_out, val_out, args.val_fraction, args.seed, test_out, args.test_fraction)
        except ValueError as e:
            print(f"error: {e}")
            return 1
        print(f"{r['train']:,} training rows -> {train_out}\n{r['validation']:,} validation rows -> {val_out}"
              + (f"\n{r['test']:,} test rows -> {test_out} (held out: training never reads it)" if test_out else ""))
        if getattr(args, "register", None):
            from bhaskera import dataversions
            full = lambda p: str(Path(p).expanduser().resolve()) if p else None
            src = {"type": "split", "from": str(args.input), "seed": args.seed}
            parts = {"train": full(train_out), "val": full(val_out), "test": full(test_out), "rows": r}
            folder = Path(full(train_out)).parent
            if any(Path(p).parent != folder for p in (full(val_out), full(test_out)) if p):
                folder = Path(full(train_out))                  # the parts are in different folders: the version is the training file
            try:
                v = dataversions.add(args.register, str(folder), f"Split of {args.input}: " + ", ".join(f"{n:,} {k}" for k, n in r.items()), src,
                                     parts=parts)
                print(f"registered as {args.register} v{v['version']}" + ("" if v.get("new", True) else " (the same rows as before)"))
            except dataversions.DataError as e:
                print(f"warning: the files were written but not registered: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
