"""Score a model that reads pictures, video or audio on held-out examples, next to its base model.

    python -m bhaskera.launcher.evaluate media --run <run id or registered name> --data val.jsonl [--format vqa] [--limit 200]
    python -m bhaskera.launcher.evaluate media --model <base folder> --adapter <adapter folder> --data val.jsonl

Each row is read in any layout the trainer reads (chatml, llava, caption, vqa, transcription, openai; see data/mm_formats.py). The
last assistant turn is the expected answer; everything before it is the question, pictures, clips and sound included. The base
model and the tuned model (base + adapter) answer with greedy decoding and are scored on:

    exact_match   same answer after lower-casing and removing punctuation and articles
    relaxed       exact_match, but numbers within 5 % count as right (the usual chart-question score)
    anls          1 - edit distance / length, 0 below 0.5 (the usual document-question score)
    token_f1      overlap of the words
    wer           word error rate, for transcription rows (lower is better)

The table says whether each change is larger than its noise (twice the standard error), as for the text benchmarks.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import string
from pathlib import Path
from typing import Iterable, Optional

from bhaskera.data.mm_formats import MEDIA, row_to_messages

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_NUM = re.compile(r"^-?\d+(\.\d+)?%?$")


class MediaEvalError(ValueError):
    pass


def normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) or ch in ".%-")
    s = _ARTICLES.sub(" ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)              # a full stop, not a decimal point
    return " ".join(s.split())


def _edit(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _number(s: str) -> Optional[float]:
    s = s.replace(",", "").strip()
    if not _NUM.match(s):
        return None
    try:
        return float(s.rstrip("%"))
    except ValueError:
        return None


def relaxed(pred: str, ref: str, tol: float = 0.05) -> float:
    p, r = normalize(pred), normalize(ref)
    a, b = _number(p), _number(r)
    if a is not None and b is not None:
        return float(abs(a - b) <= tol * abs(b)) if b != 0 else float(a == 0)
    return float(p == r)


def anls(pred: str, ref: str, threshold: float = 0.5) -> float:
    p, r = normalize(pred), normalize(ref)
    if not p and not r:
        return 1.0
    score = 1.0 - _edit(list(p), list(r)) / max(len(p), len(r))
    return score if score >= threshold else 0.0


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _words(s: str) -> list[str]:
    """Words for the word error rate: lower case, punctuation removed, every word kept (articles count)."""
    s = (s or "").lower()
    return "".join(ch if ch.isalnum() or ch.isspace() or ch == "'" else " " for ch in s).split()


def wer(pred: str, ref: str) -> float:
    r = _words(ref)
    return _edit(_words(pred), r) / max(1, len(r))


def scores(pred: str, ref: str, transcription: bool) -> dict:
    if transcription:
        return {"wer": wer(pred, ref)}
    return {"exact_match": float(normalize(pred) == normalize(ref)), "relaxed": relaxed(pred, ref),
            "anls": anls(pred, ref), "token_f1": token_f1(pred, ref)}


def summarize(name: str, per_example: list[dict]) -> dict:
    """{'<name>:<metric>': {'metric', 'value', 'stderr'}} over the examples, the format evaluate.compare reads."""
    out = {}
    for metric in sorted({k for s in per_example for k in s}):
        vals = [s[metric] for s in per_example if metric in s]
        n = len(vals)
        mean = sum(vals) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        out[f"{name}:{metric}"] = {"metric": metric, "value": mean, "stderr": sd / math.sqrt(n) if n > 1 else None, "n": n}
    return out


def read_rows(path: str, limit: Optional[int] = None) -> list[dict]:
    p = Path(os.path.expanduser(path))
    if not p.is_file():
        raise MediaEvalError(f"{p} does not exist")
    if p.suffix == ".json":
        rows = json.loads(p.read_text())
        rows = rows if isinstance(rows, list) else [rows]
    else:
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def _text_of(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    return " ".join(part.get("text", "") for part in c or [] if isinstance(part, dict) and part.get("type") == "text").strip()


def example(row: dict, fmt: Optional[str], opts: dict, base_dir: Path) -> tuple[list[dict], str, bool]:
    """(question messages with files as base64 parts, expected answer, is it a transcription) for one row."""
    msgs = row_to_messages(row, fmt, opts)
    last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=None)
    if last is None:
        raise MediaEvalError("a row has no assistant answer to compare with")
    out = []
    for m in msgs[:last]:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
            continue
        parts = []
        for part in content or []:
            kind = part.get("type")
            if kind in MEDIA:
                src = part.get(kind) or part.get("path") or part.get("url")
                if not isinstance(src, str):
                    raise MediaEvalError(f"a {kind} part has no file path")
                f = Path(os.path.expanduser(src))
                f = f if f.is_absolute() else base_dir / f
                parts.append({"type": kind, "data": base64.b64encode(f.read_bytes()).decode()})
            elif kind == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
        out.append({"role": m["role"], "content": parts})
    asked = " ".join(_text_of(m) for m in out if m.get("role") == "user").lower()
    has_audio = any(isinstance(m.get("content"), list) and any(p.get("type") == "audio" for p in m["content"]) for m in out)
    transcription = (fmt or "").lower() == "transcription" or (has_audio and "transcri" in asked)
    return out, _text_of(msgs[last]), transcription


def answer_all(host, examples: Iterable[tuple], use_adapter: bool, max_tokens: int) -> list[str]:
    from bhaskera.launcher.serve import parse_request
    answers = []
    for msgs, _, _ in examples:
        req = parse_request({"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "use_adapter": use_adapter})
        answers.append("".join(host.generate(req)).strip())
    return answers


def evaluate(host, rows: list[dict], *, name: str, fmt: Optional[str], opts: dict, base_dir: Path, has_adapter: bool,
             max_tokens: int = 128, skip_base: bool = False, keep: Optional[list] = None) -> dict:
    from bhaskera.launcher.evaluate import compare
    exs = [example(r, fmt, opts, base_dir) for r in rows]
    sides = (["tuned"] if skip_base else ["base", "tuned"]) if has_adapter else ["base"]
    result: dict = {"examples": len(exs), "format": fmt or "chatml"}
    for side in sides:
        preds = answer_all(host, exs, use_adapter=(side == "tuned"), max_tokens=max_tokens)
        per = [scores(p, ref, tr) for p, (_, ref, tr) in zip(preds, exs)]
        result[side] = summarize(name, per)
        if keep is not None:
            for i, (p, (_, ref, _), s) in enumerate(zip(preds, exs, per)):
                keep.append({"side": side, "index": i, "expected": ref, "answer": p, **s})
    if "base" in result and "tuned" in result:
        result["comparison"] = compare(result["base"], result["tuned"])
    return result


def cmd_media(args) -> int:
    from bhaskera.launcher import evaluate as ev
    from bhaskera.launcher.serve import ModelHost
    model, adapter = args.model, args.adapter
    if args.run:
        args.run = ev.resolve_run(args.store, args.run)
        m, a = ev.from_run(args.store, args.run)
        model, adapter = model or m, adapter or a
    if not model:
        raise MediaEvalError("give --model <base model folder>, or --run <mlflow run id>")
    rows = read_rows(args.data, args.limit)
    base_dir = Path(os.path.expanduser(args.media_root)) if args.media_root else Path(os.path.expanduser(args.data)).parent
    opts = json.loads(args.format_options) if args.format_options else {}
    from bhaskera.launcher import fullmodel
    original = "" if adapter or not args.run else fullmodel.original(model)      # every weight was trained: compare with the base model's folder
    host = ModelHost(model, adapter)
    if not getattr(host, "media", None):
        raise MediaEvalError(f"{model} reads only text: use 'evaluate run' with text benchmarks instead")
    keep: list = []
    name = Path(args.data).stem
    result = evaluate(host, rows, name=name, fmt=args.format, opts=opts, base_dir=base_dir, has_adapter=bool(adapter),
                      max_tokens=args.max_tokens, skip_base=args.skip_base, keep=keep)
    if original:
        result["tuned"] = result.pop("base")
        for k in keep:
            k["side"] = "tuned"
        if not args.skip_base:
            del host
            ev.free_gpu()
            before: list = []
            first = evaluate(ModelHost(original, None), rows, name=name, fmt=args.format, opts=opts, base_dir=base_dir, has_adapter=False,
                             max_tokens=args.max_tokens, keep=before)
            keep[:0] = before
            result["base"] = first["base"]
            result["comparison"] = ev.compare(result["base"], result["tuned"])
    print()
    print(ev.table(result["comparison"]) if "comparison" in result else
          "\n".join(f"{t}: {r['value']:.4f}" for side in ("base", "tuned") for t, r in (result.get(side) or {}).items()))
    Path(args.out).write_text(json.dumps(result, indent=1))
    samples = Path(args.out).with_suffix(".answers.jsonl")
    samples.write_text("\n".join(json.dumps(k) for k in keep) + "\n")
    print(f"\nsaved {args.out}; every answer is in {samples}")
    if args.run or args.mlflow:
        rid = ev.log_to_mlflow(result, args.store, args.run, name="media-eval", prefix="mmeval")
        print(f"stored with MLflow run {rid}")
    return 0


def add_parser(sub, store_default: str) -> None:
    m = sub.add_parser("media", help="score a model that reads pictures, video or audio on held-out examples")
    m.add_argument("--run", help="MLflow run id or registered name of the training run (finds the base model and the adapter)")
    m.add_argument("--model", help="base model folder")
    m.add_argument("--adapter", help="adapter folder")
    m.add_argument("--data", required=True, help="held-out examples (JSONL or JSON), in any layout the trainer reads")
    m.add_argument("--format", help="chatml (default), llava, caption, vqa, transcription or openai")
    m.add_argument("--format-options", dest="format_options", help="JSON, as data.format_options in a recipe")
    m.add_argument("--media-root", dest="media_root", help="folder for relative file paths (default: the data file's folder)")
    m.add_argument("--limit", type=int, help="use only the first N examples")
    m.add_argument("--max-tokens", type=int, default=128, dest="max_tokens", help="longest answer, in tokens (default 128)")
    m.add_argument("--skip-base", action="store_true", dest="skip_base", help="score only the tuned model")
    m.add_argument("--out", default="media_eval_results.json", help="file for the results (default media_eval_results.json)")
    m.add_argument("--store", default=store_default, help="MLflow store (default: yours)")
    m.add_argument("--mlflow", action="store_true", help="store the result in a new MLflow run when --run is not given")
    m.set_defaults(func=cmd_media)
