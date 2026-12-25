"""Model-as-judge evaluation: a stronger model reads the answers of the tuned and the base model and says which is better.

    python -m bhaskera.launcher.judge run --prompts questions.jsonl --url http://localhost:8000 \\
           --judge-url http://localhost:8001 --out judged/
    python -m bhaskera.launcher.judge run --prompts questions.jsonl --answers answers.jsonl --judge-url ... --rubric
    python -m bhaskera.launcher.judge answers --prompts questions.jsonl --url ... --side tuned --out answers.jsonl      # one model at a time

* Questions: any file the data tools read (JSONL, JSON, CSV, Parquet, ...). A row has ``prompt`` (or ``question``, ``instruction``, or
  chat ``messages``) and optionally ``reference`` (a good answer the judge may use).
* Answers: from the chat server of the tuned model (``--url``; the base answer comes from the same server with the adapter off), from two
  servers (``--a-url`` and ``--b-url``: any two models, e.g. two checkpoints, two sizes or two families), or from a file with ``prompt``, ``base`` and ``tuned`` fields (``--answers``).
* The judge is any OpenAI-style endpoint, e.g. a bigger model started with ``./submit.sh serve --model <folder>`` (``--judge-url``).
  Use a judge that is stronger than, and not the same as, the model being judged; the report says which one was used.

Default mode compares the two answers in both orders (A/B then B/A), because judges favour the first answer; a prompt counts as a win,
tie or loss for the tuned model only by what both orders say together, and the position bias of the judge is reported. ``--rubric``
scores each answer from 1 to 10 instead (against the reference when there is one).
The files written to ``--out``: ``judged.jsonl`` (every verdict with the judge's reason), ``summary.json``, ``report.md``.
"""
from __future__ import annotations


import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

from . import llm_client, rows_io

PAIR_SYSTEM = ("You are a strict, impartial judge of answers to a question. Judge helpfulness, correctness and clarity. Do not favour an answer "
               "because of its position or length. Reply with JSON only.")
RUBRIC_SYSTEM = ("You are a strict, impartial grader. Score the answer from 1 (useless or wrong) to 10 (excellent and correct). "
                 "Reply with JSON only.")


class JudgeError(Exception):
    """A problem the user can fix, in words."""


def question_of(row: dict) -> str:
    for key in ("prompt", "question", "instruction"):
        if str(row.get(key) or "").strip():
            extra = str(row.get("input") or row.get("context") or "").strip()
            return str(row[key]).strip() + (f"\n\n{extra}" if extra else "")
    msgs = row.get("messages")
    if isinstance(msgs, list):
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        if users:
            c = users[-1].get("content")
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def load_questions(path: str, limit: int = 0) -> list[dict]:
    out = []
    for _n, row, _raw in rows_io.iter_rows(path):
        if row is None:
            continue
        q = question_of(row)
        if q:
            out.append({"prompt": q, "reference": str(row.get("reference") or row.get("answer") or row.get("output") or "").strip() or None,
                        **{side: row[side] for side in ("base", "tuned") if row.get(side) is not None}})
        if limit and len(out) >= limit:
            break
    if not out:
        raise JudgeError(f"no questions found in {path} (a row needs prompt, question, instruction or messages)")
    return out


def pair_message(question: str, a: str, b: str, reference: Optional[str]) -> list[dict]:
    ref = f"\n\n[Reference answer]\n{reference}" if reference else ""
    user = (f"[Question]\n{question}{ref}\n\n[Answer A]\n{a}\n\n[Answer B]\n{b}\n\n"
            'Which answer is better? Reply with JSON only: {"winner": "A" or "B" or "tie", "reason": "<one sentence>"}')
    return [{"role": "system", "content": PAIR_SYSTEM}, {"role": "user", "content": user}]


def rubric_message(question: str, answer: str, reference: Optional[str]) -> list[dict]:
    ref = f"\n\n[Reference answer]\n{reference}" if reference else ""
    user = (f"[Question]\n{question}{ref}\n\n[Answer]\n{answer}\n\n"
            'Score the answer. Reply with JSON only: {"score": <1-10>, "reason": "<one sentence>"}')
    return [{"role": "system", "content": RUBRIC_SYSTEM}, {"role": "user", "content": user}]


def _json_of(text: str) -> Optional[dict]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)           # a reasoning judge thinks first
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def parse_pair(text: str) -> tuple[Optional[str], str]:
    """('A' | 'B' | 'tie' | None when unreadable, reason)."""
    obj = _json_of(text)
    if obj is not None:
        w = str(obj.get("winner", "")).strip().strip('"').upper()
        reason = str(obj.get("reason", "")).strip()
        if w in ("A", "B"):
            return w, reason
        if w in ("TIE", "DRAW", "EQUAL"):
            return "tie", reason
    m = re.search(r"\[\[(A|B|C)\]\]", text)                              # the common "[[A]]" convention
    if m:
        return ("tie" if m.group(1) == "C" else m.group(1)), ""
    return None, ""


def parse_score(text: str) -> tuple[Optional[float], str]:
    obj = _json_of(text)
    if obj is not None:
        try:
            s = float(obj.get("score"))
            if 1 <= s <= 10:
                return s, str(obj.get("reason", "")).strip()
        except (TypeError, ValueError):
            pass
    m = re.search(r"\b(10|[1-9])(?:\.\d+)?\s*/\s*10\b", text)
    return (float(m.group(1)), "") if m else (None, "")


def _ask(judge: dict, messages: list[dict]) -> str:
    return llm_client.chat(judge["url"], messages, model=judge.get("model", ""), max_tokens=judge.get("max_tokens", 400), temperature=0.0,
                           api_key=judge.get("api_key", ""))


def judge_pair(judge: dict, question: str, tuned: str, base: str, reference: Optional[str]) -> dict:
    """Both orders. ``score`` is the tuned model's share: 1 win in both orders, 0.5 a tie, 0 a loss in both."""
    first, why1 = parse_pair(_ask(judge, pair_message(question, tuned, base, reference)))       # A = tuned
    second, why2 = parse_pair(_ask(judge, pair_message(question, base, tuned, reference)))      # A = base
    points = []
    for verdict, tuned_is in ((first, "A"), (second, "B")):
        if verdict is None:
            continue
        points.append(0.5 if verdict == "tie" else (1.0 if verdict == tuned_is else 0.0))
    return {"first_order": first, "second_order": second, "score": (sum(points) / len(points)) if points else None,
            "unreadable": 2 - len(points), "reason": why1 or why2, "consistent": bool(points) and len(points) == 2 and points[0] == points[1]}


def judge_rubric(judge: dict, question: str, answer: str, reference: Optional[str]) -> dict:
    score, reason = parse_score(_ask(judge, rubric_message(question, answer, reference)))
    return {"score": score, "reason": reason}


def get_answers(questions: list[dict], *, url: str = "", tuned_url: str = "", base_url: str = "", max_tokens: int = 512, model: str = "",
                progress=lambda *_: None) -> list[dict]:
    """Fill ``tuned`` and ``base`` for every question that lacks them."""
    for i, q in enumerate(questions):
        if "tuned" in q and "base" in q:
            continue
        msgs = [{"role": "user", "content": q["prompt"]}]
        if url:
            q["tuned"] = llm_client.chat(url, msgs, model=model, max_tokens=max_tokens, use_adapter=True)
            q["base"] = llm_client.chat(url, msgs, model=model, max_tokens=max_tokens, use_adapter=False)
        elif tuned_url and base_url:
            q["tuned"] = llm_client.chat(tuned_url, msgs, model=model, max_tokens=max_tokens)
            q["base"] = llm_client.chat(base_url, msgs, model=model, max_tokens=max_tokens)
        else:
            raise JudgeError("answers come from --url, from --tuned-url with --base-url, or from an --answers file")
        progress(f"answers {i + 1}/{len(questions)}")
    return questions


def run(questions: list[dict], judge: dict, rubric: bool = False, progress=lambda *_: None) -> dict:
    rows = []
    for i, q in enumerate(questions):
        if rubric:
            t = judge_rubric(judge, q["prompt"], q["tuned"], q.get("reference"))
            b = judge_rubric(judge, q["prompt"], q["base"], q.get("reference"))
            rows.append({**q, "tuned_score": t["score"], "base_score": b["score"], "tuned_reason": t["reason"], "base_reason": b["reason"]})
        else:
            v = judge_pair(judge, q["prompt"], q["tuned"], q["base"], q.get("reference"))
            rows.append({**q, **v})
        progress(f"judged {i + 1}/{len(questions)}")
    return {"rows": rows, "summary": summarise(rows, rubric, judge)}


def summarise(rows: list[dict], rubric: bool, judge: dict) -> dict:
    meta = {"judge_url": judge.get("url", ""), "judge_model": judge.get("model", ""), "mode": "rubric" if rubric else "pairwise", "questions": len(rows)}
    if rubric:
        t = [r["tuned_score"] for r in rows if r["tuned_score"] is not None]
        b = [r["base_score"] for r in rows if r["base_score"] is not None]
        mt, mb = (sum(t) / len(t) if t else None), (sum(b) / len(b) if b else None)
        return {**meta, "tuned_mean": mt, "base_mean": mb, "delta": (mt - mb) if mt is not None and mb is not None else None,
                "unscored": len(rows) * 2 - len(t) - len(b)}
    scored = [r for r in rows if r["score"] is not None]
    wins = sum(1 for r in scored if r["score"] > 0.5)
    losses = sum(1 for r in scored if r["score"] < 0.5)
    ties = len(scored) - wins - losses
    picks = [r[k] for r in scored for k in ("first_order", "second_order") if r[k] in ("A", "B")]
    n = len(scored)
    return {**meta, "scored": n, "wins": wins, "ties": ties, "losses": losses,
            "win_rate": (sum(r["score"] for r in scored) / n) if n else None,
            "consistent": sum(1 for r in scored if r["consistent"]) / n if n else None,
            "position_bias_toward_A": (sum(1 for p in picks if p == "A") / len(picks)) if picks else None,
            "unreadable_verdicts": sum(r["unreadable"] for r in rows)}


def verdict_text(s: dict) -> str:
    na, nb = s.get("names") or ["tuned model", "base model"]
    if s["mode"] == "rubric":
        if s["delta"] is None:
            return "the judge's scores could not be read"
        return (f"{na} {s['tuned_mean']:.2f} vs {nb} {s['base_mean']:.2f} out of 10 ({s['delta']:+.2f}) over {s['questions']} questions"
                + (f"; {s['unscored']} answers got no readable score" if s["unscored"] else ""))
    if s["win_rate"] is None:
        return "the judge's verdicts could not be read"
    out = (f"{na} wins {s['wins']} against {nb}, ties {s['ties']}, loses {s['losses']} of {s['scored']} (score {s['win_rate']:.0%}; 50% means no difference); "
           f"the judge agreed with itself in both orders on {s['consistent']:.0%}")
    if s["position_bias_toward_A"] is not None and abs(s["position_bias_toward_A"] - 0.5) > 0.2:
        out += f"; WARNING: it picked the first answer {s['position_bias_toward_A']:.0%} of the time, so read the result with care"
    return out


def write_outputs(result: dict, out: str | Path) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "judged.jsonl", "w", encoding="utf-8") as f:
        for r in result["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=1))
    s = result["summary"]
    lines = ["# Model-as-judge result", "", f"Judge: `{s['judge_model'] or s['judge_url']}` ({s['mode']})", "", verdict_text(s), ""]
    if s["mode"] == "pairwise":
        losses = [r for r in result["rows"] if r["score"] is not None and r["score"] < 0.5][:10]
        if losses:
            lines += [f"## Where {(s.get('names') or ['the tuned model'])[0]} lost", ""]
            lines += [f"- **{r['prompt'][:140]}** ({r['reason'] or 'no reason given'})" for r in losses]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return ["judged.jsonl", "summary.json", "report.md"]


def write_answers(a) -> int:
    try:
        questions = load_questions(a.prompts, a.limit)
        if a.side == "both":                  # one server with an adapter: tuned with it on, base with it off
            get_answers(questions, url=a.url, max_tokens=a.max_tokens, progress=lambda m: print(m, flush=True))
        else:
            for i, q in enumerate(questions):
                q[a.side] = llm_client.chat(a.url, [{"role": "user", "content": q["prompt"]}], max_tokens=a.max_tokens)
                print(f"answers {i + 1}/{len(questions)}", flush=True)
    except (JudgeError, llm_client.ClientError, rows_io.RowsError) as e:
        print(f"error: {e}")
        return 1
    Path(a.out).write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Model-as-judge evaluation.", formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--prompts", required=True, help="JSONL file of questions")
    r.add_argument("--url", default="", help="ExaAI chat server of the tuned model (the base answer is the same server, adapter off)")
    r.add_argument("--a-url", "--tuned-url", default="", dest="tuned_url", help="chat server of model A (any model: another checkpoint, size or family)")
    r.add_argument("--b-url", "--base-url", default="", dest="base_url", help="chat server of model B, compared with model A")
    r.add_argument("--a-name", default="", help="what to call model A in the report (default: model A, or tuned model with --url)")
    r.add_argument("--b-name", default="", help="what to call model B in the report (default: model B, or base model with --url)")
    r.add_argument("--answers", help="a file with prompt, base and tuned fields instead of servers")
    r.add_argument("--judge-url", required=True, help="chat server of the judge model")
    r.add_argument("--judge-model", default="", help="the judge's model name, if its server needs one")
    r.add_argument("--judge-key", default="", help="API key for the judge endpoint, if it needs one")
    r.add_argument("--rubric", action="store_true", help="score each answer 1-10 instead of comparing")
    r.add_argument("--limit", type=int, default=0, help="judge only the first N questions")
    r.add_argument("--max-tokens", type=int, default=512, help="length of the answers asked for")
    r.add_argument("--out", default="judged", help="folder for the report (default judged)")
    r.add_argument("--mlflow-run", help="log the result with this training run")
    w = sub.add_parser("answers", help="write one model's answers to a file, to judge later with run --answers")
    w.add_argument("--prompts", required=True, help="JSONL file of questions, or a file this command wrote for the other model")
    w.add_argument("--url", required=True, help="chat server of the model")
    w.add_argument("--side", required=True, choices=("tuned", "base", "both"),
                   help="which of the two models this is; both: a server with an adapter answers as each (adapter on, then off)")
    w.add_argument("--limit", type=int, default=0, help="only the first N questions")
    w.add_argument("--max-tokens", type=int, default=512, help="length of the answers asked for")
    w.add_argument("--out", required=True, help="JSONL file to write")
    a = p.parse_args(argv)
    if a.action == "answers":
        return write_answers(a)
    try:
        questions = load_questions(a.answers or a.prompts, a.limit)
        if a.answers:
            missing = [q for q in questions if "tuned" not in q or "base" not in q]
            if missing:
                raise JudgeError("every row of --answers needs prompt, base and tuned")
        else:
            get_answers(questions, url=a.url, tuned_url=a.tuned_url, base_url=a.base_url, max_tokens=a.max_tokens, progress=lambda m: print(m, flush=True))
        judge = {"url": a.judge_url, "model": a.judge_model, "api_key": a.judge_key}
        result = run(questions, judge, a.rubric, progress=lambda m: print(m, flush=True))
        two = bool(a.tuned_url and a.base_url and not a.url)
        result["summary"]["names"] = [a.a_name or ("model A" if two else "tuned model"), a.b_name or ("model B" if two else "base model")]
    except (JudgeError, llm_client.ClientError, rows_io.RowsError) as e:
        print(f"error: {e}")
        return 1
    files = write_outputs(result, a.out)
    print("\n" + verdict_text(result["summary"]))
    print(f"wrote {', '.join(str(Path(a.out) / f) for f in files)}")
    if a.mlflow_run:
        from .evaluate import _store_default
        from .register import make_client
        c = make_client(_store_default())
        s = result["summary"]
        for k in ("win_rate", "consistent", "tuned_mean", "base_mean", "delta"):
            if s.get(k) is not None:
                c.log_metric(a.mlflow_run, f"judge_{k}", float(s[k]))
        c.log_artifacts(a.mlflow_run, a.out, "judge")
    return 0


if __name__ == "__main__":
    sys.exit(main())
