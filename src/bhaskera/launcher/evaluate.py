"""Judge a fine-tuned model with the standard benchmarks (EleutherAI lm-evaluation-harness), next to the base model.

    python -m bhaskera.launcher.evaluate run --run <mlflow run id or registered name> --tasks arc_easy,hellaswag --limit 200
    python -m bhaskera.launcher.evaluate run --model <base model folder> --adapter <adapter folder> --tasks mmlu
    python -m bhaskera.launcher.evaluate prepare --tasks arc_easy,hellaswag      # download the datasets (needs internet)
    python -m bhaskera.launcher.evaluate show results.json                       # print a saved comparison again
    python -m bhaskera.launcher.evaluate init-task --name my_test --data my.jsonl  # a test from your own question/answer file
    python -m bhaskera.launcher.evaluate run ... --tasks my_test --save-samples    # keep every example's answer
    python -m bhaskera.launcher.evaluate review lm_eval_results_samples            # what got fixed, broken, or stays wrong
    python -m bhaskera.launcher.evaluate media --run <run> --data val.jsonl          # pictures, video or audio: held-out answers scored

``run`` evaluates the base model and the tuned model (base + adapter) on the same tasks, prints a table with the change and
whether it is larger than the noise, saves ``results.json``, and, when a run is named, stores the numbers and the table
with that MLflow run (metrics ``lmeval_<task>_<metric>_base``, ``..._tuned`` and ``..._delta``). With ``--run`` the base model
and the adapter are found from the training run itself (the adapter that ``logging.mlflow_log_adapter`` stored).

Your own tests: ``init-task`` writes a task definition for a JSONL file of questions and answers into a ``tasks`` folder. A ``tasks``
folder in the current directory, ``$BHASKERA_TASKS_DIR`` or ``--tasks-dir`` is added to the harness's own tasks, so ``--tasks my_test`` works.
``--save-samples`` keeps each example's prompt, expected answer and response for the base and the tuned model, and ``review`` sorts them.

It needs the harness (``pip install "lm-eval>=0.4.5"``, installed by ``install-bhaskera.sh``) and the task datasets in the
Hugging Face cache. Compute nodes usually have no internet: run ``prepare`` once on a machine that has it. Use ``slurm/eval.sbatch``
(``./submit.sh eval ...``) to run it on a GPU node.
"""
from __future__ import annotations

from bhaskera import paths

import argparse
import difflib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_TASKS = "arc_easy,hellaswag"
_PREFERRED = ("acc_norm", "acc", "exact_match", "pass@1", "f1", "bleu", "rouge1", "word_perplexity", "perplexity")
_LOWER_IS_BETTER = ("perplexity", "loss", "bits_per_byte", "wer", "ter")


class EvalError(Exception):
    """A problem the user can fix (shown without a traceback)."""


def _primary_key(entry: dict) -> Optional[str]:
    """The "metric,filter" key to show for one task's results, or None when it has no number."""
    # metric keys look like "acc,none" (metric, filter); other numbers in an entry, such as sample_len, are not scores
    numbers = [k for k, v in entry.items() if "," in k and isinstance(v, (int, float)) and not isinstance(v, bool) and "_stderr" not in k]
    if not numbers:
        return None
    for want in _PREFERRED:
        # GSM8K and others score twice: "strict-match" wants the exact "#### 42" layout, which chat models rarely write;
        # the other filter finds the final number wherever it is, so it measures the maths rather than the layout
        found = sorted((k for k in numbers if k.split(",")[0] == want), key=lambda k: k.split(",", 1)[1] == "strict-match")
        if found:
            return found[0]
    return numbers[0]


def primary_metric(entry: dict) -> Optional[tuple[str, float, Optional[float]]]:
    """(metric name, value, standard error) to show for one task's results, or None when it has no number."""
    key = _primary_key(entry)
    if key is None:
        return None
    se = entry.get(key.replace(",", "_stderr,", 1))
    return key.split(",")[0], float(entry[key]), float(se) if isinstance(se, (int, float)) and not isinstance(se, bool) else None


def flatten(results: dict) -> dict[str, dict]:
    """{task: {'metric': name, 'value': v, 'stderr': se}} from the ``results`` of ``simple_evaluate``."""
    out = {}
    for task, entry in (results or {}).items():
        pm = primary_metric(entry)
        if pm:
            out[task] = {"metric": pm[0], "value": pm[1], "stderr": pm[2], "filter": _primary_key(entry).split(",", 1)[1]}
    return out


def higher_is_better(metric: str) -> bool:
    return not any(word in metric for word in _LOWER_IS_BETTER)


def compare(base: dict[str, dict], tuned: dict[str, dict]) -> list[dict]:
    """One row per task found in both: values, the change, and whether it is bigger than twice its standard error."""
    rows = []
    for task in sorted(set(base) & set(tuned)):
        b, t = base[task], tuned[task]
        delta = t["value"] - b["value"]
        noise = math.sqrt((b["stderr"] or 0) ** 2 + (t["stderr"] or 0) ** 2)
        known = b["stderr"] is not None and t["stderr"] is not None
        significant = known and abs(delta) > 2 * noise
        better = (delta > 0) == higher_is_better(b["metric"])
        rows.append({"task": task, "metric": b["metric"], "base": b["value"], "tuned": t["value"], "delta": delta,
                     "stderr": noise if known else None, "significant": bool(significant),
                     "verdict": ("better" if better else "worse") if significant else "no clear change"})
    return rows


def table(rows: list[dict]) -> str:
    if not rows:
        return "no task has a number in both runs"
    head = ["task", "metric", "base", "tuned", "change", "verdict"]
    body = [[r["task"], r["metric"], f"{r['base']:.4f}", f"{r['tuned']:.4f}", f"{r['delta']:+.4f}", r["verdict"]] for r in rows]
    widths = [max(len(x[i]) for x in [head] + body) for i in range(len(head))]
    fmt = lambda row: "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip()
    return "\n".join([fmt(head), fmt(["-" * w for w in widths])] + [fmt(r) for r in body])


def model_args(model: str, adapter: Optional[str] = None, dtype: str = "bfloat16", four_bit: bool = False,
               parallelize: bool = False) -> str:
    """The ``model_args`` string of the harness' Hugging Face model."""
    for value in (model, adapter or ""):
        if "," in value:
            raise EvalError(f"a comma in {value!r} cannot be passed to the harness; use a path without commas")
    parts = [f"pretrained={model}", f"dtype={dtype}"]
    if _needs_remote_code(model):                 # the folder brings its own model code (auto_map), as training allowed it
        parts.append("trust_remote_code=True")
    if adapter:
        parts.append(f"peft={adapter}")
    if four_bit:
        parts.append("load_in_4bit=True")
    if parallelize:                               # spread the layers over every GPU the job has, for a model too big for one
        parts.append("parallelize=True")
    return ",".join(parts)


def api_args(name: str, base_url: str, tokenizer: str, concurrent: int = 8) -> str:
    """``model_args`` of the harness' OpenAI-style completions model, for the vLLM server a multi-node job starts. ``name`` is the
    served model name: ``base``, or ``tuned`` for the adapter. Log-likelihood tests need the prompt's token log-probs, which vLLM returns."""
    for value in (tokenizer,):
        if "," in value:
            raise EvalError(f"a comma in {value!r} cannot be passed to the harness; use a path without commas")
    parts = [f"model={name}", f"base_url={base_url.rstrip('/')}/v1/completions", f"tokenizer={tokenizer}", "tokenizer_backend=huggingface",
             f"num_concurrent={concurrent}", "max_retries=3", "tokenized_requests=False"]
    if _needs_remote_code(tokenizer):
        parts.append("trust_remote_code=True")
    return ",".join(parts)


def eval_context_len(model: str, cap: int = 8192) -> int:
    """The context vLLM keeps room for: the model's own limit, at most ``cap`` (benchmark questions are short; a long limit only takes memory)."""
    try:
        cfg = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        return cap
    cfg = cfg.get("text_config") or cfg.get("thinker_config", {}).get("text_config") or cfg
    n = cfg.get("max_position_embeddings") if isinstance(cfg, dict) else None
    return min(cap, int(n)) if isinstance(n, int) and n > 0 else cap


def api_ready() -> Optional[str]:
    """None when the harness can ask a server (its "api" extra is installed); else what to install."""
    import importlib.util
    missing = [m for m in ("tenacity", "aiohttp", "requests") if importlib.util.find_spec(m) is None]
    return None if not missing else (f"a benchmark on several nodes needs the harness' server support ({', '.join(missing)} missing): "
                                     f'pip install "lm-eval[api]>=0.4.5" into the ExaAI environment')


class VllmForEval:
    """vLLM serving the model (and the adapter as ``tuned``) over every node of the job, for as long as the benchmark runs."""

    def __init__(self, model: str, adapter: Optional[str], *, nodes: int, gpus_per_node: int, dtype: str = "bfloat16",
                 log: Callable[[str], None] = lambda s: print(s, flush=True), spawn=None):
        self.model, self.adapter, self.nodes, self.gpn, self.dtype, self.log = model, adapter, nodes, gpus_per_node, dtype, log
        self.spawn, self.proc, self.url = spawn, None, ""

    def __enter__(self) -> "VllmForEval":
        import subprocess
        from . import serve_vllm
        python = serve_vllm.vllm_python()
        if not python:
            raise EvalError("a benchmark on several nodes runs the model with vLLM, which is not installed: " + serve_vllm.install_hint())
        msg = serve_vllm.adapter_mismatch(self.model, self.adapter) if self.adapter else None
        if msg:
            raise EvalError(msg)
        port = serve_vllm.free_port()
        cmd = serve_vllm.build_command(python, self.model, self.adapter, port, tensor_parallel=self.gpn, pipeline_parallel=self.nodes,
                                       max_model_len=eval_context_len(self.model), dtype=self.dtype, trust_remote_code=_needs_remote_code(self.model))
        self.log(f"== starting vLLM on {self.nodes} nodes x {self.gpn} GPUs: " + " ".join(cmd))
        self.proc = (self.spawn or subprocess.Popen)(cmd, env=serve_vllm.compiler_env(python), start_new_session=True)
        self.url = f"http://127.0.0.1:{port}"
        try:
            serve_vllm.wait_ready(self.url, self.proc, timeout=3600)
        except serve_vllm.VllmError as e:
            self.__exit__(None, None, None)
            raise EvalError(str(e))
        self.log("== vLLM is ready")
        return self

    def __exit__(self, *exc) -> None:
        import signal
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                self.proc.kill()


def _needs_remote_code(folder: str) -> bool:
    """True when a local model folder brings its own Python code (``auto_map`` in config.json), like recipes.needs_remote_code."""
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and bool(cfg.get("auto_map"))


def load_harness():
    from bhaskera.models.compat import hub_kernels_off_by_default
    hub_kernels_off_by_default()
    try:
        from lm_eval import evaluator, tasks
    except ImportError as e:
        raise EvalError('the evaluation harness is not installed: pip install "lm-eval>=0.4.5" '
                        "(install-bhaskera.sh does it; it needs internet)") from e
    return evaluator, tasks


def tasks_dir(given: Optional[str] = None) -> Optional[str]:
    """The folder with the user's own task definitions: --tasks-dir, $BHASKERA_TASKS_DIR, or ./tasks when it exists."""
    if given:
        if not Path(given).is_dir():
            raise EvalError(f"the tasks folder {given} does not exist")
        return str(Path(given).resolve())
    for c in (os.environ.get("BHASKERA_TASKS_DIR"), "tasks"):
        if c and Path(c).is_dir():
            return str(Path(c).resolve())
    return None


def make_manager(tasks_mod, include: Optional[str]):
    return tasks_mod.TaskManager(include_path=include) if include else tasks_mod.TaskManager()


def check_tasks(names: list[str], known: Optional[list[str]] = None, include: Optional[str] = None) -> None:
    """Refuse a task name that does not exist, with the closest real name."""
    if known is None:
        _ev, tasks = load_harness()
        known = list(make_manager(tasks, include).all_tasks)
    unknown = [n for n in names if n not in known]
    if unknown:
        lines = []
        for n in unknown:
            near = difflib.get_close_matches(n, known, n=3, cutoff=0.6)
            lines.append(f"'{n}' is not a task" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        raise EvalError("; ".join(lines))


def leaf_count(task_manager, name: str, _seen=None) -> int:
    """How many single tasks a task name runs: 1 for a task, the sum of its parts for a group (MMLU: 57). The harness
    applies --limit to each of them, so a group needs a smaller limit. Anything unreadable counts as 1."""
    try:
        idx = task_manager.task_index
        entry = idx.get(name)
        kind = getattr(getattr(entry, "kind", None), "name", "")
        seen = _seen if _seen is not None else set()
        if entry is None or name in seen:
            return 1
        seen.add(name)
        if kind == "GROUP":
            parts = (entry.cfg or {}).get("task") or []
            parts = parts if isinstance(parts, list) else [parts]
            return max(1, sum(leaf_count(task_manager, p, seen) if isinstance(p, str) else 1 for p in parts))
        if kind == "TAG":
            return max(1, sum(1 for e in idx.values()
                              if name in (e.tags or ()) and getattr(e.kind, "name", "") in ("TASK", "PY_TASK")))
    except Exception:  # noqa: BLE001 - a wrong count only changes how many questions a quick check asks
        return 1
    return 1


def split_limit(tasks: list[str], limit: Optional[int], task_manager) -> dict:
    """{limit per single task: [task names]} so that each name asks about ``limit`` questions in all, not per part."""
    if not limit or task_manager is None:
        return {limit: list(tasks)}
    out: dict = {}
    for t in tasks:
        out.setdefault(max(1, -(-int(limit) // leaf_count(task_manager, t))), []).append(t)
    return out


def _merge_results(parts: list[dict]) -> dict:
    """One harness result from several runs over different tasks: their per-task tables joined."""
    out = dict(parts[0])
    for part in parts[1:]:
        for k, v in part.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = {**out[k], **v}
            elif k not in out:
                out[k] = v
    return out


def evaluate_model(evaluator, args: str, tasks: list[str], limit: Optional[int], num_fewshot: Optional[int],
                   batch_size: str, device: Optional[str] = None, task_manager=None, log_samples: bool = False, backend: str = "hf") -> dict:
    """One benchmark run; returns the harness' full result dict. backend "local-completions" asks a vLLM server instead of loading the model.
    With a limit, a group such as MMLU shares it among its parts (200 in all, not 200 for each of 57 subjects)."""
    if limit and task_manager is None:
        try:
            from lm_eval.tasks import TaskManager
            task_manager = TaskManager()
        except Exception:  # noqa: BLE001 - no index: the limit applies per part, as the harness does
            task_manager = None
    extra = {"task_manager": task_manager} if task_manager is not None else {}
    runs = [evaluator.simple_evaluate(model=backend, model_args=args, tasks=names, num_fewshot=num_fewshot, batch_size=batch_size,
                                      limit=lim, device=device, log_samples=log_samples, **extra)
            for lim, names in split_limit(tasks, limit, task_manager).items()]
    return runs[0] if len(runs) == 1 else _merge_results(runs)


def sample_records(task: str, samples: list[dict], metric: str, filt: Optional[str] = None) -> list[dict]:
    """One compact line per example: id, prompt, expected answer, the model's response and its score. A task scored with
    several filters lists each example once per filter: only the filter of the score shown is kept."""
    out = []
    for i, smp in enumerate(samples or []):
        if filt and smp.get("filter") not in (None, filt):
            continue
        arg = (smp.get("arguments") or [[None]])
        arg0 = arg[0] if isinstance(arg, list) and arg else arg
        prompt = arg0[0] if isinstance(arg0, (list, tuple)) and arg0 else smp.get("doc")
        resp = smp.get("filtered_resps") or smp.get("resps") or [""]
        while isinstance(resp, (list, tuple)) and resp:
            resp = resp[0]
        score = smp.get(metric)
        out.append({"task": task, "id": smp.get("doc_id", i), "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt, default=str),
                    "target": smp.get("target"), "response": resp if isinstance(resp, str) else json.dumps(resp, default=str),
                    "score": float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None})
    return out


def save_samples(side: str, result: dict, flat: dict, folder: str | Path) -> int:
    """Write samples_<task>_<side>.jsonl for every task of a harness result; returns the number of examples."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for task, smp in (result.get("samples") or {}).items():
        metric = (flat.get(task) or {}).get("metric", "")
        rows = sample_records(task, smp, metric, (flat.get(task) or {}).get("filter"))
        with open(folder / f"samples_{_clean(task)}_{side}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n += len(rows)
    return n


def free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def evaluate_pair(model: str, adapter: Optional[str], tasks: list[str], *, limit: Optional[int] = None,
                  num_fewshot: Optional[int] = None, batch_size: str = "auto", dtype: str = "bfloat16", four_bit: bool = False,
                  device: Optional[str] = None, skip_base: bool = False, evaluator=None, task_manager=None,
                  gpus: int = 1, samples_dir: Optional[str] = None, log: Callable[[str], None] = lambda s: print(s, flush=True),
                  api: Optional[str] = None, side: str = "base") -> dict:
    """The base model and the tuned model on the same tasks. Returns everything that is saved.
    ``api``: the address of a vLLM server that serves them (several nodes); the model is then not loaded here.
    ``side``: what a model without an adapter is called in the result (evaluate_two)."""
    if evaluator is None:
        evaluator, _ = load_harness()
    out: dict[str, Any] = {"model": model, "adapter": adapter, "tasks": tasks, "limit": limit, "num_fewshot": num_fewshot}
    spread = gpus > 1
    if spread or api:
        device = None                             # the layers are placed over the GPUs, not on one device
    backend = "local-completions" if api else "hf"
    if api and not str(batch_size).isdigit():
        batch_size = "16"                         # questions per request to the server; it batches them across requests as well
    margs = (lambda ad: api_args("tuned" if ad else "base", api, model)) if api else (lambda ad: model_args(model, ad, dtype, four_bit, spread))
    if not skip_base:
        log(f"== {side} model: {model}")
        base = evaluate_model(evaluator, margs(None), tasks, limit, num_fewshot, batch_size, device,
                              task_manager, bool(samples_dir), backend)
        out[side] = flatten(base.get("results"))
        if samples_dir:
            save_samples(side, base, out[side], samples_dir)
        free_gpu()
    if adapter:
        log(f"== tuned model: {model} + {adapter}")
        tuned = evaluate_model(evaluator, margs(adapter), tasks, limit, num_fewshot, batch_size, device,
                               task_manager, bool(samples_dir), backend)
        out["tuned"] = flatten(tuned.get("results"))
        if samples_dir:
            save_samples("tuned", tuned, out["tuned"], samples_dir)
        free_gpu()
    if "base" in out and "tuned" in out:
        out["comparison"] = compare(out["base"], out["tuned"])
    return out


def evaluate_two(run_on: Callable, base: str, tuned: str, skip_base: bool = False) -> dict:
    """The base model and a model with every weight trained: two folders, one after the other. Same result as evaluate_pair."""
    out: dict[str, Any] = {}
    if not skip_base:
        out = run_on(base, None, skip_base=False)
    second = run_on(tuned, None, skip_base=False, side="tuned")
    out = {**second, **out, "model": base, "adapter": None, "tuned_model": tuned, "tuned": second["tuned"]}
    if "base" in out:
        out["comparison"] = compare(out["base"], out["tuned"])
    return out


def load_samples(folder: str | Path, side: str) -> dict[str, dict]:
    """{task: {id: record}} from the samples_*_<side>.jsonl files of a folder."""
    out: dict[str, dict] = {}
    for f in sorted(Path(folder).glob(f"samples_*_{side}.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["task"], {})[r["id"]] = r
    return out


def review(folder: str | Path, threshold: float = 0.5) -> dict[str, dict]:
    """Per task: how many examples tuning fixed, broke, left wrong, and left right, and the records of the last three groups'
    interesting cases ('broken' and 'still_wrong')."""
    base, tuned = load_samples(folder, "base"), load_samples(folder, "tuned")
    if not tuned:
        raise EvalError(f"no samples_*_tuned.jsonl in {folder}: run with --save-samples and an adapter")
    out = {}
    for task, rows in tuned.items():
        groups = {"fixed": [], "broken": [], "still_wrong": [], "still_right": []}
        for i, t in rows.items():
            b = (base.get(task) or {}).get(i)
            t_ok = t["score"] is not None and t["score"] >= threshold
            b_ok = None if b is None or b["score"] is None else b["score"] >= threshold
            if t_ok:
                groups["still_right" if b_ok in (True, None) else "fixed"].append({**t, "base_response": b and b["response"]})
            else:
                groups["broken" if b_ok else "still_wrong"].append({**t, "base_response": b and b["response"]})
        out[task] = groups
    return out


def write_review(summary: dict[str, dict], folder: str | Path) -> list[str]:
    """review_<task>.jsonl with the broken and still-wrong examples: what to look at, and what to correct in the data."""
    written = []
    for task, g in summary.items():
        rows = [{"group": name, **r} for name in ("broken", "still_wrong") for r in g[name]]
        if rows:
            path = Path(folder) / f"review_{_clean(task)}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            written.append(str(path))
    return written


def cmd_review(args) -> int:
    summary = review(args.folder, args.threshold)
    for task, g in summary.items():
        n = sum(len(v) for v in g.values())
        print(f"\n{task}: {n} examples | right now {len(g['still_right']) + len(g['fixed'])} | fixed by tuning {len(g['fixed'])}"
              f" | broken by tuning {len(g['broken'])} | still wrong {len(g['still_wrong'])}")
        for name, label in (("broken", "BROKEN (the base model had it right)"), ("still_wrong", "STILL WRONG")):
            for r in g[name][:args.show]:
                print(f"  {label}\n    prompt:   {r['prompt'][:200]!r}\n    expected: {str(r['target'])[:120]!r}\n    answered: {r['response'][:160]!r}")
    for path in write_review(summary, args.folder):
        print(f"wrote {path}")
    return 0


_TASK_TEMPLATE = """# Your own test, written by: python -m bhaskera.launcher.evaluate init-task
# Each line of the data file has a question and an answer. The model is asked "Question: ... Answer:" and passes an example when the
# first line of its reply contains the expected answer (ignoring case and punctuation). The check is in {name}_utils.py next to this
# file: change it, or `metric_list`, for other kinds of tests (the harness's documentation describes them). Run it with:
#   ./submit.sh eval --run <run id> --tasks {name} --save-samples
task: {name}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: generate_until
doc_to_text: "Question: {{{{{question}}}}}\\nAnswer:"
doc_to_target: "{{{{{answer}}}}}"
process_results: !function {name}_utils.process_results
generation_kwargs:
  until: ["\\n"]
  do_sample: false
  max_gen_toks: 64
metric_list:
  - metric: contains
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""

_UTILS_TEMPLATE = """import unicodedata


def _words(text):
    # Letters, their vowel signs and digits of every script stay; punctuation becomes a space; invisible joiners go.
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else "" if unicodedata.category(c) == "Cf" else " " for c in text)
    return " ".join(kept.split())


def process_results(doc, results):
    got, want = _words(results[0]), _words(doc["{answer}"])
    return {{"contains": float(bool(want) and f" {{want}} " in f" {{got}} ")}}      # whole words: 4 is not in 14
"""


_TEXT_TASK_TEMPLATE = """# Held-out test of your own, written by: python -m bhaskera.launcher.evaluate init-task --kind text
# The model reads every row of the test data (never used in training) and the score is how well it predicts the text:
# word and byte perplexity and bits per byte, lower is better. Run it with:
#   ./submit.sh eval --run <run id> --tasks {name}
task: {name}
dataset_path: {loader}
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: loglikelihood_rolling
doc_to_text: ""
doc_to_target: !function {name}_utils.doc_to_target
metric_list:
  - metric: word_perplexity
  - metric: byte_perplexity
  - metric: bits_per_byte
metadata:
  version: 1.0
"""

_TEXT_UTILS_TEMPLATE = '"""Turns one row of the test data into the text the model is scored on, whatever its layout."""\n\n\ndef _turns(turns):\n    out = []\n    for t in turns or []:\n        if isinstance(t, dict):\n            who = t.get("role") or t.get("from") or ""\n            said = t.get("content") if "content" in t else t.get("value", "")\n            out.append(f"{who}: {said}" if who else str(said))\n    return out\n\n\ndef doc_to_target(doc):\n    for key in ("messages", "conversations", "conversation"):\n        if isinstance(doc.get(key), list):\n            return "\\n".join(_turns(doc[key]))\n    if doc.get("text"):\n        return str(doc["text"])\n    parts = [doc.get(k) for k in ("system", "instruction", "input", "prompt", "question", "context",\n                                   "output", "response", "completion", "answer", "chosen")]\n    return "\\n".join(str(p) for p in parts if p)\n'


def _text_source(path: Path) -> tuple[str, str]:
    """(loader, data_files) for a test file or a folder of them (a downloaded dataset's _splits/test)."""
    kinds = {".jsonl": "json", ".json": "json", ".ndjson": "json", ".parquet": "parquet", ".csv": "csv", ".arrow": "arrow"}
    files = [f for f in sorted(path.iterdir()) if f.is_file()] if path.is_dir() else [path]
    ext = lambda f: f.name.lower().removesuffix(".gz").rsplit(".", 1)[-1]
    loaders = {kinds.get("." + ext(f)) for f in files}
    if not files or None in loaders or len(loaders) != 1:
        raise EvalError(f"{path}: the test data must be JSONL, JSON, Parquet, CSV or Arrow files of one type")
    return loaders.pop(), (str(path) + "/*" if path.is_dir() else str(path))


def cmd_init_task(args) -> int:
    import re
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,60}", args.name):
        raise EvalError("the test name is letters, digits and _, starting with a letter")
    data = Path(args.data).resolve()
    out = Path(args.out)
    if getattr(args, "kind", "qa") == "text":
        if not data.exists():
            raise EvalError(f"the test data {args.data} does not exist")
        loader, files = _text_source(data)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.name}.yaml"
        path.write_text(_TEXT_TASK_TEMPLATE.format(name=args.name, data=files, loader=loader))
        (out / f"{args.name}_utils.py").write_text(_TEXT_UTILS_TEMPLATE)
        print(f"wrote {path}\nrun it with:  ./submit.sh eval --run <run id> --tasks {args.name}")
        return 0
    if not data.is_file():
        raise EvalError(f"the data file {args.data} does not exist")
    first = json.loads(next(l for l in data.read_text().splitlines() if l.strip()))
    for field in (args.question_field, args.answer_field):
        if field not in first:
            raise EvalError(f"the first line of {args.data} has no '{field}' (it has: {', '.join(first)}); use --question-field / --answer-field")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}.yaml"
    path.write_text(_TASK_TEMPLATE.format(name=args.name, data=data, question=args.question_field, answer=args.answer_field))
    (out / f"{args.name}_utils.py").write_text(_UTILS_TEMPLATE.format(answer=args.answer_field))
    print(f"wrote {path}\nrun it with:  ./submit.sh eval --run <run id> --tasks {args.name} --save-samples")
    return 0


def _clean(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def resolve_run(store: str | Path, ref: str) -> str:
    """A run id as it is, or the run behind a registry name (name, name:3, name@champion)."""
    from .register import RUN_ID, RegisterError, resolve_in_store
    if RUN_ID.match(ref or "") or list(Path(store).glob(f"*/{ref}/meta.yaml")):
        return ref
    try:
        return resolve_in_store(str(store), ref)
    except RegisterError as e:
        raise EvalError(f"no run {ref} in {store}, and {e}")


def from_run(store: str | Path, run_id: str) -> tuple[str, Optional[str]]:
    """(base model folder, adapter folder) of a training run in an MLflow file store. A run that trained every weight gives
    (its own model folder, None); fullmodel.original() names the base model of such a folder."""
    store = Path(store)
    hits = list(store.glob(f"*/{run_id}/meta.yaml"))
    if not hits:                                    # not a run id: maybe a name in the model registry (name, name:3, name@champion)
        from .register import RegisterError, resolve_in_store
        try:
            hits = list(store.glob(f"*/{resolve_in_store(str(store), run_id)}/meta.yaml"))
        except RegisterError as e:
            raise EvalError(f"no run {run_id} in {store}, and {e}")
        if not hits:
            raise EvalError(f"no run {run_id} in {store}")
    run = hits[0].parent
    model = ""
    try:
        model = (run / "params" / "model.name").read_text().strip()
    except OSError:
        pass
    adapter = run / "artifacts" / "adapter"
    if not model:
        raise EvalError(f"run {run_id} has no model.name parameter; give --model")
    if not (adapter / "adapter_config.json").exists():
        from . import fullmodel
        if fullmodel.trains_everything(run):          # no adapter: the trained model itself
            try:
                return fullmodel.folder(run), None
            except fullmodel.FullModelError as e:
                raise EvalError(f"run {run_id}: {e}")
        raise EvalError(f"run {run_id} has no stored adapter; train with logging.mlflow_log_adapter: true, or give --adapter")
    return model, str(adapter)


def log_to_mlflow(result: dict, store: str, run_id: Optional[str], experiment: str = "bhaskera-eval", name: str = "lm-eval",
                  samples_dir: Optional[str] = None, prefix: str = "lmeval") -> str:
    """Store metrics, the table and the full result with a run (an existing training run, or a new one). Returns the run id."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow.tracking import MlflowClient
    uri = store if "://" in store else f"file://{Path(store).resolve()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    folder = "lm_eval" if prefix == "lmeval" else prefix        # text benchmarks keep their original artifact folder
    if run_id is None:
        exp = client.get_experiment_by_name(experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(experiment)
        run_id = client.create_run(exp_id, run_name=name).info.run_id
    for side in ("base", "tuned"):
        for task, r in (result.get(side) or {}).items():
            client.log_metric(run_id, f"{prefix}_{_clean(task)}_{_clean(r['metric'])}_{side}", r["value"])
    for row in result.get("comparison", []):
        client.log_metric(run_id, f"{prefix}_{_clean(row['task'])}_{_clean(row['metric'])}_delta", row["delta"])
        if row.get("stderr") is not None:         # the change's error margin: the page colours only a change bigger than twice it
            client.log_metric(run_id, f"{prefix}_{_clean(row['task'])}_{_clean(row['metric'])}_noise", row["stderr"])
    if result.get("comparison"):
        rows = result["comparison"]
        client.log_table(run_id, data={k: [r[k] for r in rows] for k in ("task", "metric", "base", "tuned", "delta", "verdict")},
                         artifact_file=f"{folder}/comparison.json")
    client.log_dict(run_id, result, f"{folder}/results.json")
    if samples_dir and Path(samples_dir).is_dir():
        client.log_artifacts(run_id, str(samples_dir), f"{folder}/samples")
    return run_id


def _store_default() -> str:
    return paths.mlflow_store()


def _gpus_per_node() -> int:
    """GPUs of each node of this job: Slurm says it; else the cluster profile; else 1."""
    n = os.environ.get("SLURM_GPUS_ON_NODE", "")
    if n.isdigit() and int(n) > 0:
        return int(n)
    try:
        from . import cluster_profile
        return int(cluster_profile.current().gpus_per_node or 1)
    except Exception:
        return 1


def cmd_run(args) -> int:
    tasks = [t for t in args.tasks.split(",") if t]
    if not tasks:
        raise EvalError("give at least one task with --tasks")
    model, adapter = args.model, args.adapter
    if args.run:
        args.run = resolve_run(args.store, args.run)        # the result is stored with this run, so it must be an id, not a registry name
        m, a = from_run(args.store, args.run)
        model, adapter = model or m, adapter or a
    if not model:
        raise EvalError("give --model <base model folder>, or --run <mlflow run id>")
    from . import fullmodel
    trained = model if args.run and not adapter and fullmodel.original(model) else ""      # every weight was trained: two whole models to compare
    if not adapter and not trained and not args.skip_base:
        print("no adapter given: only the base model is evaluated")
    include = tasks_dir(args.tasks_dir)
    check_tasks(tasks, include=include)
    evaluator, tasks_mod = load_harness()
    samples_dir = (args.samples_dir or str(Path(args.out).with_suffix("")) + "_samples") if args.save_samples else None
    nodes = getattr(args, "nodes", 1) or 1
    pair = dict(limit=args.limit, num_fewshot=args.num_fewshot, batch_size=args.batch_size, dtype=args.dtype, four_bit=args.four_bit,
                device=args.device, skip_base=args.skip_base, evaluator=evaluator, gpus=getattr(args, "gpus", 1) or 1,
                task_manager=make_manager(tasks_mod, include) if include else None, samples_dir=samples_dir)
    if nodes > 1:
        if args.four_bit:
            raise EvalError("4-bit loading is for a benchmark on one node; on several nodes the model is split over them instead")
        need = api_ready()
        if need:
            raise EvalError(need)
        def run_on(m, a, **kw):
            with VllmForEval(m, a, nodes=nodes, gpus_per_node=_gpus_per_node(), dtype=args.dtype) as server:
                return evaluate_pair(m, a, tasks, api=server.url, **{**pair, **kw})
        result = evaluate_two(run_on, fullmodel.original(trained), trained, args.skip_base) if trained else run_on(model, adapter)
        result["nodes"] = nodes
    else:
        def run_on(m, a, **kw):
            return evaluate_pair(m, a, tasks, **{**pair, **kw})
        result = evaluate_two(run_on, fullmodel.original(trained), trained, args.skip_base) if trained else run_on(model, adapter)
    print()
    print(table(result.get("comparison", [])) if "comparison" in result else
          "\n".join(f"{t}: {r['metric']} = {r['value']:.4f}" for side in ("base", "tuned") for t, r in (result.get(side) or {}).items()))
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"\nsaved {args.out}")
    if samples_dir:
        print(f"every example's answer is in {samples_dir}; see what changed with:  python -m bhaskera.launcher.evaluate review {samples_dir}")
    if args.run or args.mlflow:
        rid = log_to_mlflow(result, args.store, args.run, samples_dir=samples_dir)
        print(f"stored with MLflow run {rid}")
    return 0


def cmd_prepare(args) -> int:
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    tasks = [t for t in args.tasks.split(",") if t]
    _ev, tasks_mod = load_harness()
    include = tasks_dir(args.tasks_dir)
    check_tasks(tasks, include=include)
    manager = make_manager(tasks_mod, include)
    for name in tasks:
        print(f"downloading {name} ...", flush=True)
        tasks_mod.get_task_dict([name], manager)            # building the task downloads its dataset into the cache
    print("done: the datasets are in the Hugging Face cache")
    return 0


def cmd_cached(args) -> int:
    """Whether every task's dataset is already in the Hugging Face cache (checked offline, so nothing is downloaded).
    Prints {"missing": [...]} and exits 0 when nothing is missing, 3 when something is."""
    os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")
    tasks = [t for t in args.tasks.split(",") if t]
    _ev, tasks_mod = load_harness()
    include = tasks_dir(args.tasks_dir)
    check_tasks(tasks, include=include)
    manager = make_manager(tasks_mod, include)
    missing = []
    for name in tasks:
        try:
            tasks_mod.get_task_dict([name], manager)
        except Exception:
            missing.append(name)
    print(json.dumps({"missing": missing}))
    return 3 if missing else 0


def cmd_show(args) -> int:
    result = json.loads(Path(args.file).read_text())
    print(table(result.get("comparison", [])))
    return 0


def cmd_where(args) -> int:
    """For job scripts: "<base model> <adapter or -> <run id>" of a run. The run id is there because a registered name such as
    my-model@champion works for finding the model, but MLflow only accepts a real run id when scores are logged."""
    from bhaskera import paths
    store = args.store or paths.mlflow_store()
    run_id = resolve_run(store, args.run)
    model, adapter = from_run(store, run_id)
    print(model, adapter or "-", run_id)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    paths.apply_cache_env()                      # benchmark data lives in the run folder, unless the user keeps it at home already
    p = argparse.ArgumentParser(prog="bhaskera-evaluate", description="Benchmark a tuned model against its base model.")
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", help="MLflow run id of the training run: finds the base model and the adapter, stores the result there")
    r.add_argument("--model", help="base model folder")
    r.add_argument("--adapter", help="adapter folder (adapter_config.json, adapter_model.safetensors)")
    r.add_argument("--tasks", default=DEFAULT_TASKS, help=f"comma-separated harness tasks (default {DEFAULT_TASKS})")
    r.add_argument("--limit", type=int, help="use only this many examples per task (quick check)")
    r.add_argument("--num-fewshot", type=int, dest="num_fewshot", help="worked examples shown before each question (default: each test's own)")
    r.add_argument("--batch-size", default="auto", dest="batch_size", help="questions per GPU batch (default auto)")
    r.add_argument("--dtype", default="bfloat16", help="model precision (default bfloat16)")
    r.add_argument("--4bit", action="store_true", dest="four_bit", help="load the base model in 4 bit (as QLoRA trained it)")
    r.add_argument("--device", help="device, for example cuda:0 (default: the first GPU)")
    r.add_argument("--gpus", type=int, default=1, help="GPUs to spread the model over, for a model too big for one (default 1)")
    r.add_argument("--nodes", type=int, default=1, help="nodes of the job: more than 1 serves the model with vLLM over all of them (needs vLLM)")
    r.add_argument("--skip-base", action="store_true", dest="skip_base", help="evaluate only the tuned model")
    r.add_argument("--tasks-dir", dest="tasks_dir", help="folder with your own task definitions (default: ./tasks or $BHASKERA_TASKS_DIR)")
    r.add_argument("--save-samples", action="store_true", dest="save_samples", help="keep every example's prompt, answer and response, to review mistakes")
    r.add_argument("--samples-dir", dest="samples_dir", help="where --save-samples writes (default: <out>_samples)")
    r.add_argument("--out", default="lm_eval_results.json", help="file for the results (default lm_eval_results.json)")
    r.add_argument("--store", default=_store_default(), help="MLflow store (default ~/mlflow-runs)")
    r.add_argument("--mlflow", action="store_true", help="store the result in a new MLflow run when --run is not given")
    pr = sub.add_parser("prepare")
    pr.add_argument("--tasks", default=DEFAULT_TASKS, help="comma-separated tests to download")
    pr.add_argument("--tasks-dir", dest="tasks_dir", help="folder of your own tests (default ./tasks)")
    ca = sub.add_parser("cached", help="are the tests' datasets already downloaded? (checked offline)")
    ca.add_argument("--tasks", default=DEFAULT_TASKS, help="comma-separated tests")
    ca.add_argument("--tasks-dir", dest="tasks_dir", help="folder of your own tests (default ./tasks)")
    it = sub.add_parser("init-task", help="write a test definition for your own question/answer JSONL file")
    it.add_argument("--name", required=True, help="name of the new test")
    it.add_argument("--data", required=True, help="JSONL file, one example per line (with --kind text: a test file or folder)")
    it.add_argument("--kind", choices=("qa", "text"), default="qa",
                    help="qa: questions and answers, scored on the answer (default); text: held-out test data, scored on perplexity")
    it.add_argument("--question-field", default="question", dest="question_field", help="field that holds the question (default question)")
    it.add_argument("--answer-field", default="answer", dest="answer_field", help="field that holds the answer (default answer)")
    it.add_argument("--out", default="tasks", help="folder for the task definition (default ./tasks)")
    rv = sub.add_parser("review", help="what tuning fixed, broke, or left wrong, from the saved samples")
    rv.add_argument("folder", help="the folder --save-samples wrote")
    rv.add_argument("--show", type=int, default=3, help="examples to print per group (default 3)")
    rv.add_argument("--threshold", type=float, default=0.5, help="a score at or above this counts as right")
    sh = sub.add_parser("show")
    sh.add_argument("file", help="a results file written by run")
    wh = sub.add_parser("where", help="print the base model folder, the adapter folder (- when there is none) and the run id of a run")
    wh.add_argument("run", help="a run id or a registered name (name, name:3, name@alias)")
    wh.add_argument("--store", help="MLflow store (default: the usual one)")
    from bhaskera.launcher import mm_eval
    mm_eval.add_parser(sub, _store_default())
    args = p.parse_args(argv)
    try:
        if args.action == "media":
            return args.func(args)
        return {"run": cmd_run, "prepare": cmd_prepare, "cached": cmd_cached, "show": cmd_show, "init-task": cmd_init_task, "review": cmd_review, "where": cmd_where}[args.action](args)
    except (EvalError, ValueError) as e:
        print(f"error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
