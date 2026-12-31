"""Start a training, chat-server or benchmark job from the dashboard (the Start button).

The page sends a small form, never a command. Everything that reaches ``submit.sh`` is checked here first:

* a recipe is one of the files this module lists itself (the ``recipes`` folder of the working folder or the kit, and
  any folder in ``$BHASKERA_RECIPES``), picked by file name;
* nodes, hours and the example limit are whole numbers in a fixed range;
* a run id is 32 hex characters and belongs to a run that has an adapter;
* benchmark task names are letters, digits, ``_``, ``-`` and commas.

The command is a list of arguments (no shell). ``SKIP_QOS_CHECK`` and ``SKIP_PREFLIGHT`` are removed from its
environment: the page never skips a check. ``check`` runs the same script with ``DRY_RUN=1`` (limits and preflight, no
job). A runaway guard allows a few starts per hour. Set ``BHASKERA_HUB_LAUNCH=0`` to turn the buttons off.
"""
from __future__ import annotations

import getpass
import os
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .. import dataparts, dataversions, diskguard, downloads, paths

RUN_ID = re.compile(r"^[0-9a-f]{32}$")
TASKS = re.compile(r"^[A-Za-z0-9_,\-]{1,200}$")
RECIPE_FILE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}\.ya?ml$")
SUBMITTED = re.compile(r"(?i)submitted (?:batch )?job (\d+)")             # submit.sh says "submitted job N"; a bare sbatch says "Submitted batch job N"
TEST_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
PLACEHOLDER = re.compile(r"<project>|<username>|REPLACE_")
RESTARTABLE = ("serve", "eval")       # jobs whose start settings are kept so Restart can send them again
SET_ASIDE = "_set_aside"              # not an environment variable: the checkpoint folder a training Restart moves aside before it submits
HIDDEN_TAG = "exaai.hidden"           # set on a model version taken off the page; MLflow keeps the version
KINDS = ("train", "restart", "serve", "eval", "resume", "register", "cancel", "recipe", "tokenize", "evaltask", "sweep", "tool")
TOOLS = ("recommend", "export", "clean", "split", "judge")
DATA_FORMATS = ("chatml", "alpaca", "sharegpt", "prompt_completion", "dolly", "qa", "scored_response", "tool_calling", "reasoning", "text")
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
MAX_NODES, MAX_HOURS, MAX_LIMIT = 1024, 720, 100000
STARTS_PER_HOUR = 12
MIN_GAP_S = 2.0
TIMEOUT_S = 180
MODELS_TTL_S = 30                   # the registry list in the dialogs is refreshed in the background when older than this
OPTIONS_TTL_S = 10                  # the page's form options are rebuilt in the background when older than this


def _methods() -> dict:
    from .recipes import METHODS
    return METHODS


def _card_note(text) -> str:
    """The note kept with a registered version, without the command-line hint older versions carry."""
    lines = [x for x in str(text or "").splitlines() if not x.startswith("Use: the adapter needs the base model")]
    return "\n".join(lines).strip()[:900]

import threading as _threading
_MEDIA_SLOTS = _threading.BoundedSemaphore(4)


class LaunchError(ValueError):
    """The form is not acceptable; the text says why, in words for the person who filled it in."""


RESERVATION_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _reservation(form: dict) -> dict:
    """A Slurm reservation typed on the page (nodes an administrator set aside): passed to submit.sh for this job."""
    name = form.get("reservation") or ""
    if not name:
        return {}
    if not isinstance(name, str) or not RESERVATION_NAME.fullmatch(name.strip()):
        raise LaunchError("a reservation name is letters, digits, '.', '-' and '_' (ask your administrator for it)")
    return {"BHASKERA_RESERVATION": name.strip()}


def find_kit(env: Optional[dict] = None, cwd: Optional[Path] = None) -> Optional[Path]:
    """The run folder (the one with submit.sh): $BHASKERA_WORKDIR, the current folder, the run folder used last, then the user's own default
    folder (see ``paths.default_folder``), which is made from the shared kit when it does not exist yet. The shared kit itself is never used as
    a run folder."""
    kit = paths.run_folder(env, cwd) or paths.ensure_default(env)
    if kit is not None and str(kit) not in paths._REFRESHED:          # once per folder and process: the job scripts follow the module
        paths._REFRESHED.add(str(kit))
        updated = paths.refresh_scripts(kit, env)
        if updated:
            print(f"Updated the job scripts in {kit} to this ExaAI version: {', '.join(updated)} (old copies kept as <name>.before-<date>)", flush=True)
    return kit


def recipe_dirs(kit: Path, env: Optional[dict] = None) -> list[Path]:
    env = os.environ if env is None else env
    dirs = [kit / "recipes"] + [Path(p) for p in (env.get("BHASKERA_RECIPES") or "").split(":") if p]
    seen, out = set(), []
    for d in dirs:
        d = d.expanduser()
        if d.is_dir() and d.resolve() not in seen:
            seen.add(d.resolve())
            out.append(d.resolve())
    return out


def _describe(path: Path) -> dict:
    """What the form shows about a recipe: model, method, strategy, and whether it still has placeholders."""
    import yaml
    info = {"file": path.name, "folder": str(path.parent), "model": "", "method": "", "strategy": "", "ready": True, "why": "", "tokenize": False}
    try:
        text = path.read_text()
        raw = yaml.safe_load(text) or {}
    except (OSError, yaml.YAMLError):
        return {**info, "ready": False, "why": "the file cannot be read as YAML"}
    if not isinstance(raw, dict):
        return {**info, "ready": False, "why": "not a recipe"}
    model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    info["model"] = os.path.basename(str(model.get("name", "")).rstrip("/"))
    lora = raw.get("lora") if isinstance(raw.get("lora"), dict) else {}
    quant = str(model.get("quantization") or "")
    info["method"] = "QLoRA" if quant == "qlora" else ("LoRA" if lora.get("enabled") else "full fine-tune")
    train = raw.get("training") if isinstance(raw.get("training"), dict) else {}
    dist = train.get("distributed") if isinstance(train.get("distributed"), dict) else {}
    info["strategy"] = str(dist.get("strategy") or "")
    res = raw.get("resources") if isinstance(raw.get("resources"), dict) else {}
    if isinstance(res.get("gpu"), str) and res["gpu"]:
        info["gpu"] = res["gpu"]                                   # the GPU type the recipe was made for; Train preselects it
    fsdp = dist.get("fsdp") if isinstance(dist.get("fsdp"), dict) else {}
    pipe = dist.get("pipeline") if isinstance(dist.get("pipeline"), dict) else {}
    try:
        if info["strategy"] == "fsdp" and "HYBRID" in str(fsdp.get("sharding_strategy", "")).upper():
            info["shard"] = int(fsdp.get("hsdp_shard_size") or 0)
        if info["strategy"] == "pipeline":
            info["stages"] = int(pipe.get("stages", 4))
    except (TypeError, ValueError):
        pass
    if "tokenize" in path.name or ("model" not in raw and "data" in raw):
        info["tokenize"], info["ready"], info["why"] = True, False, "a tokenizing recipe; run it with ./submit.sh tokenize"
    elif PLACEHOLDER.search(re.sub(r"(?m)^\s*#.*$", "", text)):        # comments may mention the placeholders
        info["ready"], info["why"] = False, "still has <project>/<username> or REPLACE_ placeholders: copy it, fill them in, and keep it in your own recipes folder"
    return info


def list_recipes(kit: Path, env: Optional[dict] = None) -> list[dict]:
    out = []
    for d in recipe_dirs(kit, env):
        for f in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml"))):
            if RECIPE_FILE.match(f.name):
                out.append(_describe(f))
    return out


def _int(value, name: str, low: int, high: int, required: bool = True) -> Optional[int]:
    if value in (None, ""):
        if required:
            raise LaunchError(f"{name} is missing")
        return None
    if isinstance(value, bool) or not re.fullmatch(r"\d{1,7}", str(value)):
        raise LaunchError(f"{name} must be a whole number")
    n = int(value)
    if not low <= n <= high:
        raise LaunchError(f"{name} must be between {low} and {high}")
    return n


def _vllm_ready(env) -> bool:
    from . import serve_vllm
    return serve_vllm.available(env)


def _check_tokenized_cache(root: str) -> None:
    """Refuse "Add tokenized data" for a folder that is not a tokenized cache, so it is not listed as one by mistake."""
    from . import recipes
    if not Path(root).is_dir() or recipes.cache_info(Path(root)) is None:
        raise LaunchError(f"{root} is not a tokenized cache: it needs metadata.json and .parquet files, as Tokenize "
                          "writes them. For raw data use Add a folder.")


def _context_parallel(recipe: Path) -> int:
    try:
        import yaml
        doc = yaml.safe_load(recipe.read_text()) or {}
        return int((((doc.get("training") or {}).get("distributed") or {}).get("context_parallel")) or 1)
    except Exception:
        return 1


def _save_dir(recipe: Path) -> str:
    """Where a recipe keeps its checkpoints, or "" when it keeps none."""
    try:
        import yaml
        ck = (yaml.safe_load(recipe.read_text()) or {}).get("checkpoint") or {}
        return str(ck.get("save_dir") or "") if ck.get("enabled", True) else ""
    except Exception:
        return ""


def _sweep_params(params, mode: str) -> dict:
    """The options a sweep varies, each with a list of values (or, in random mode, one range); refuses anything odd."""
    if not isinstance(params, dict) or not 1 <= len(params) <= 6:
        raise LaunchError("add between one and six options to vary")
    for key, values in params.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", key):
            raise LaunchError(f"'{key}' is not an option name (for example training.lr)")
        if isinstance(values, list):
            if not 1 <= len(values) <= 12 or not all(isinstance(v, (int, float, bool, str)) and len(str(v)) <= 80 for v in values):
                raise LaunchError(f"{key}: give between one and twelve values (numbers, true/false or short text)")
        elif not (isinstance(values, dict) and len(values) == 1 and mode == "random"):
            raise LaunchError(f"{key}: give a list of values (a range such as uniform, loguniform, int or choice only works in random mode)")
    return params


class Launcher:
    def __init__(self, kit: Optional[Path], *, runs: Callable[[], list[dict]], env: Optional[dict] = None,
                 run: Callable[..., "subprocess.CompletedProcess"] = subprocess.run, clock: Callable[[], float] = time.time,
                 store: Optional[str] = None, describe: Optional[Callable[[str, str], dict]] = None,
                 jobs: Optional[Callable[[], list[dict]]] = None, background: Optional[bool] = None):
        self.kit, self._store, self._describe, self._jobs = kit, store, describe, jobs
        # Starts answer at once and submit.sh runs in a thread when the real submit.sh is used; a test's fake runner gets the result directly.
        self._bg = (run is subprocess.run) if background is None else background
        self._runs, self._env, self._run, self._clock = runs, dict(os.environ if env is None else env), run, clock
        if not self._env.get("SLURM_ACCOUNT"):                        # ask Slurm which account this user has (it is not always the login name)
            from . import account
            try:
                self._env["SLURM_ACCOUNT"] = account.resolve(self._env, getpass.getuser())[0]
            except Exception:
                self._env["SLURM_ACCOUNT"] = getpass.getuser()
        self.downloads = downloads.Manager(self._env)
        self.after_change: Optional[Callable[[], None]] = None        # called after something the page lists was changed
        self._lock = threading.Lock()
        self._starts: list[float] = []
        self._last = 0.0
        self._pending: dict = {}                    # token -> None while submit.sh runs, then its result
        # The registry list needs MLflow (about 10 s to import on a busy login node, then about 1 s a call). The dialogs get the last
        # list at once and it is refreshed in the background when older than MODELS_TTL_S, so opening a dialog never waits on MLflow.
        self._models_cache: Optional[list[dict]] = None
        self._models_at = 0.0
        self._models_lock = threading.Lock()
        # The form options take a few seconds to build on a busy login node (runs, registry, recipes, caches). The page gets the last
        # ones at once and they are rebuilt in the background, so opening a dialog does not wait; anything the page changes clears them.
        self._opts_cache: Optional[dict] = None
        self._opts_at = 0.0
        self._opts_lock = threading.Lock()

    def disabled_reason(self) -> str:
        if self._env.get("BHASKERA_HUB_LAUNCH", "1") == "0":
            return "Starting jobs from this page is turned off (BHASKERA_HUB_LAUNCH=0)."
        if self.kit is None:
            return "submit.sh was not found. Start the hub from your working folder (the copy of the kit) or set BHASKERA_WORKDIR."
        missing = [v for v in ("BHASKERA_DIR", "SLURM_ACCOUNT") if not self._env.get(v)]
        if missing:
            return f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set in the shell that started this page; set {'it' if len(missing) == 1 else 'them'} and start it again."
        return ""

    def options(self) -> dict:
        reason = self.disabled_reason()
        from . import cluster_profile
        prof = cluster_profile.current()
        try:
            rules = [{"max_nodes": r.max_nodes, "partition": r.name, "max_hours": r.max_hours} for r in prof.partitions]
        except Exception:
            rules = []
        recipes = list_recipes(self.kit, self._env) if self.kit else []
        catalog, caches = self._model_catalog(), self._caches()
        for r in recipes:
            if not r["ready"] and not r.get("tokenize"):
                r["shared"] = self._shared_fill(Path(r["folder"]) / r["file"], catalog, caches) is not None
        runs = [{"run_id": r["run_id"], "name": r["name"], "status": r["status"], "steps": self._steps(r["run_id"])} for r in self._runs() if r.get("has_model", r.get("has_adapter"))]
        dirs = self._model_dirs()
        return {"enabled": not reason, "reason": reason, "recipes": recipes, "runs": runs, "stopped": self._stopped(), "models": self._models(),
                "caches": caches, "model_folders": self._model_folders(), "model_catalog": catalog, "methods": {k: {"label": v["label"], "about": v["about"], "kinds": list(v["kinds"])} for k, v in _methods().items()},
                "starters": self._starters(), "schema": self._schema(), "own_tests": self._own_tests(),
                "datasets": self._datasets(), "downloaded": downloads.records(), "model_dirs": [m for m in dirs if m["source"] != "shared"],
                "shared_models": [m for m in dirs if m["source"] == "shared"], "model_removed": [m for m in self._model_dirs(all_=True) if (self._model_marks().get(m["path"]) or {}).get("hidden")],
                "partitions": rules, "starts_per_hour": STARTS_PER_HOUR, "vllm": _vllm_ready(self._env),
                "gpus_per_node": prof.gpus_per_node, "default_hours": 2, "max_nodes": MAX_NODES, "max_hours": MAX_HOURS,
                "gpu_types": self._gpu_types(), "default_gpu": getattr(prof, "gpu", "")}

    @staticmethod
    def _gpu_types() -> list[dict]:
        """The GPU types of the cluster profile, for the GPU menu (empty when the profile names one GPU)."""
        from . import cluster_profile
        base = cluster_profile.load()
        out = []
        for name in base.gpu_types:
            try:
                t = base.with_gpu(name)
            except (ValueError, TypeError):
                continue
            out.append({"name": name, "label": t.gpu_name or name, "gpus_per_node": t.gpus_per_node, "gpu_mem_gb": t.gpu_mem_gb,
                        "cpu_arch": t.cpu_arch, "partitions": [{"max_nodes": r.max_nodes, "partition": r.name, "max_hours": r.max_hours}
                                                               for r in t.partitions]})
        return out

    @staticmethod
    def _profile_for(form: dict):
        """The cluster profile for the GPU type picked on the page (the profile's default when none is picked)."""
        from . import cluster_profile
        gpu = form.get("gpu") or ""
        if not gpu:
            return cluster_profile.current()
        if not isinstance(gpu, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", gpu):
            raise LaunchError("pick a GPU type from the list")
        try:
            return cluster_profile.load().with_gpu(gpu)
        except ValueError as e:
            raise LaunchError(str(e))

    def options_fast(self) -> dict:
        """options() for the page: the last result at once, rebuilt in the background when old; built now only the first time."""
        cached = self._opts_cache
        if cached is None:
            with self._opts_lock:                   # requests that arrive together share one build
                if self._opts_cache is None:
                    self._opts_cache, self._opts_at = self.options(), time.monotonic()
                return self._opts_cache
        if time.monotonic() - self._opts_at > OPTIONS_TTL_S and self._opts_lock.acquire(blocking=False):
            def again():
                try:
                    self._opts_cache, self._opts_at = self.options(), time.monotonic()
                except Exception:
                    pass
                finally:
                    self._opts_lock.release()
            threading.Thread(target=again, daemon=True).start()
        return cached

    def forget_options(self) -> None:
        self._opts_cache = None

    def _check_gpus(self, info: dict, nodes: int, form: Optional[dict] = None) -> None:
        """HSDP and Pipeline need a GPU count the shard group or the stages divide; say so now, not after the queue."""
        per_node = self._profile_for(form or {}).gpus_per_node
        if not per_node:
            return
        total = nodes * per_node
        if info.get("shard") is not None:
            size = info["shard"] or per_node
            if total % size:
                raise LaunchError(f"{info['file']} shards each group over {size} GPUs, which does not divide the {total} GPUs of {nodes} "
                                  f"{'node' if nodes == 1 else 'nodes'}: change the number of nodes or hsdp_shard_size")
        if info.get("stages") and total % info["stages"]:
            raise LaunchError(f"{info['file']} cuts the model into {info['stages']} stages, which does not divide the {total} GPUs of {nodes} "
                              f"{'node' if nodes == 1 else 'nodes'}: change the number of nodes or the stages")

    def _shared_fill(self, path: Path, catalog: Optional[list] = None, caches: Optional[list] = None) -> Optional[str]:
        """A shipped recipe with <project>/<username> placeholders, filled from what this cluster shares: the model folder of the same name
        from the shared models, the shared tokenised data made for that model, and checkpoints in your run folder. None when anything is missing."""
        try:
            import yaml
            text = path.read_text()
            raw = yaml.safe_load(text) or {}
        except (OSError, ValueError, ImportError):
            return None
        if not isinstance(raw, dict) or not isinstance(raw.get("model"), dict) or "<project>" not in text:
            return None
        subs = self._placeholder_values(raw, path, catalog, caches)
        if subs is None:
            return None
        body = []
        for line in text.splitlines():
            key, sep, val = line.partition(":")
            v = val.strip()
            if sep and v in subs and not line.lstrip().startswith("#"):
                line = key + ": " + (subs[v] if subs[v] else "null")
            body.append(line)
        filled = "\n".join(l for l in body if not l.lstrip().startswith("#") or "<project>" not in l) + "\n"
        if "<project>" in filled or "REPLACE" in filled:
            return None
        return "# Filled in by ExaAI from " + path.name + " with the model and data shared on this cluster.\n" + filled

    def _placeholder_values(self, raw: dict, path: Path, catalog: Optional[list], caches: Optional[list]) -> Optional[dict]:
        """{placeholder text in the recipe: what to put there} for the model, the data and the checkpoint folder.
        None when something has no shared match. A validation folder with no match becomes "" (train without one)."""
        old_model = str(raw["model"].get("name") or "")
        base = Path(old_model).name.lower()
        models = {Path(m["path"]).name.lower(): m["path"] for m in (catalog if catalog is not None else self._model_catalog())}
        if not base or base not in models:
            return None
        subs = {old_model: models[base]}
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        shared = [c for c in (caches if caches is not None else self._caches()) if c.get("shared")]
        for key, suffix in (("tokenized_path", "_train"), ("val_tokenized_path", "_val")):
            old = str(data.get(key) or "")
            if not old or ("<project>" not in old and "REPLACE" not in old):
                continue
            hits = sorted(c["path"] for c in shared if base in Path(c["path"]).name.lower() and Path(c["path"]).name.endswith(suffix))
            if hits:
                subs[old] = hits[0]
            elif key == "val_tokenized_path":
                subs[old] = ""                               # no shared validation split: train without one
            else:
                return None
        checkpoint = raw.get("checkpoint") if isinstance(raw.get("checkpoint"), dict) else {}
        if "<project>" in str(checkpoint.get("save_dir") or ""):
            subs[str(checkpoint["save_dir"])] = str(self.kit / "checkpoints" / path.stem)
        return subs

    def _recipe_path(self, name) -> Path:
        if not isinstance(name, str) or not RECIPE_FILE.match(name):
            raise LaunchError("pick a recipe from the list")
        folder = None
        for d in recipe_dirs(self.kit, self._env):
            if (d / name).is_file():
                folder = d
                break
        if folder is None:
            raise LaunchError("that recipe is not in the list")
        info = _describe(folder / name)
        if not info["ready"]:
            filled = self._shared_fill(folder / name)
            if filled is None:
                raise LaunchError(f"{name} cannot be started: {info['why']}")
            out = self.kit / "recipes" / (Path(name).stem + "-shared.yaml")       # a filled copy in the run folder; the shipped one is left as it is
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists() or out.read_text() != filled:
                out.write_text(filled)
            return out
        return folder / name

    def _models(self) -> list[dict]:
        """The registry list for the dialogs: the cached one at once (refreshed in the background when old), loaded only the first time."""
        if self._models_cache is None:
            return self.refresh_models()
        if time.monotonic() - self._models_at > MODELS_TTL_S and self._models_lock.acquire(blocking=False):
            def again():
                try:
                    self._models_cache, self._models_at = self._load_models(), time.monotonic()
                finally:
                    self._models_lock.release()
            threading.Thread(target=again, daemon=True).start()
        return self._models_cache

    def path_hints(self, prefix: str, kind: str) -> list[str]:
        """Completions for a path box on the page (see pathhint)."""
        from . import pathhint
        from .recipes import shared_folders
        shared = [str(p) for k in ("models", "data") for p in shared_folders(self._env, k)]
        return pathhint.suggest(prefix, kind if kind in ("dir", "data", "file") else "dir", pathhint.starts(self.kit, self._env),
                                pathhint.hidden_roots(self._env), shared)

    def refresh_models(self) -> list[dict]:
        """Load the registry list now (at start-up in the background, and right after a model is registered)."""
        self._models_cache, self._models_at = self._load_models(), time.monotonic()
        return self._models_cache

    def _load_models(self) -> list[dict]:
        """The models already in the registry (name, number of versions, aliases), to offer when registering another version."""
        try:
            from . import register
            ours = [{**m, "versions": [v for v in m["versions"] if v["tags"].get("framework") == "bhaskera" and v["tags"].get(HIDDEN_TAG) != "1"]} for m in register.listing_in_store(self._store or register._store_default())]
            return [{"name": m["name"], "versions": len(m["versions"]), "aliases": sorted({a for v in m["versions"] for a in v["aliases"]}),
                     "refs": [{"ref": f"{m['name']}:{v['version']}", "version": v["version"], "run_id": v["run_id"], "aliases": v["aliases"],
                               "run_name": v["tags"].get("run_name", ""), "base_model": v["tags"].get("base_model", ""),
                               "eval_loss": v["tags"].get("eval_loss", ""), "eval_accuracy": v["tags"].get("eval_accuracy", ""), "note": _card_note(v.get("description"))} for v in m["versions"]]}
                    for m in ours if m["versions"]]
        except Exception:
            return []

    def _register(self, form: dict, dry: bool) -> dict:
        """Save the adapter of a trained run in the model registry under a name. Quick, so no Slurm job: the command runs here."""
        from . import register
        run = self._run_id(form.get("run"))
        name, alias = form.get("name"), form.get("alias") or None
        if not isinstance(name, str) or not register.NAME.match(name):
            raise LaunchError("a model name is letters, digits, _, - and . (at most 64), starting with a letter or digit")
        if alias is not None and (not isinstance(alias, str) or not register.ALIAS.match(alias)):
            raise LaunchError("an alias is letters, digits, _ and - (at most 32), starting with a letter")
        if dry:
            return {"ok": True, "job": None, "dry": True, "output": f"Looks fine: run {run[:8]} would be registered as {name}" + (f" with the alias {alias}" if alias else "")}
        note = form.get("note") or ""
        if not isinstance(note, str) or len(note) > 2000:
            raise LaunchError("the hand-off note is text of at most 2000 characters")
        cmd = [sys.executable, "-m", "bhaskera.launcher.register", "add", "--run", run, "--name", name] + (["--alias", alias] if alias else []) + (["--note", note] if note.strip() else [])
        if self._store:
            cmd += ["--store", self._store]
        try:
            done = self._run(cmd, cwd=str(self.kit), env={k: v for k, v in self._env.items()}, capture_output=True, text=True, timeout=60,
                             stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "job": None, "dry": False, "output": "registering took too long; try again"}
        if done.returncode == 0:
            self.refresh_models()                   # the next dialog shows the new version at once
        return {"ok": done.returncode == 0, "job": None, "dry": False, "output": ((done.stdout or "") + (done.stderr or "")).strip()[-2000:]}

    def _sweep(self, form: dict, dry: bool) -> dict:
        """A hyperparameter sweep: one recipe per combination of values, each queued as its own training job (see sweep.py).
        Check first writes the trial recipes and lists them; Start also queues them, as many as the partition allows."""
        import yaml
        from . import sweep
        recipe = self._recipe_path(form.get("recipe"))
        nodes = _int(form.get("nodes"), "nodes", 1, MAX_NODES)
        hours = _int(form.get("hours"), "hours", 1, MAX_HOURS, required=False)
        name = form.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}", name):
            raise LaunchError("a sweep name is letters, digits, '.', '_' and '-' (at most 48), starting with a letter or digit")
        mode = form.get("mode", "grid")
        if mode not in ("grid", "random"):
            raise LaunchError("the mode is grid or random")
        trials = _int(form.get("trials"), "trials", 1, sweep.MAX_TRIALS, required=mode == "random") or 0
        params = _sweep_params(form.get("params"), mode)
        spec = {"name": name, "recipe": recipe.name, "nodes": nodes, "hours": hours, "mode": mode, "trials": trials, "seed": int(form.get("seed") or 0), "params": params}
        try:
            base = yaml.safe_load(recipe.read_text()) or {}
            out_dir = self.kit / "sweeps" / name
            plans, paths = sweep.prepare(spec, base, out_dir)
        except (ValueError, yaml.YAMLError) as e:
            raise LaunchError(str(e))
        self._check_gpus(_describe(recipe), nodes, form)
        self._check_data(recipe)
        self._check_disk(recipe)
        listing = f"{len(plans)} trials of {recipe.name}, {nodes} {'node' if nodes == 1 else 'nodes'} each:\n\n{sweep.table(plans)}"
        if dry:
            return {"ok": True, "job": None, "dry": True, "output": listing + f"\n\nNothing was submitted. Start queues all {len(plans)} jobs."}
        return self._queue_sweep(spec, out_dir, paths, plans, listing)

    def _queue_sweep(self, spec: dict, out_dir, paths, plans, listing: str) -> dict:
        """Queue the trials of a sweep, as many as this page may start this hour."""
        from . import sweep
        if not self._lock.acquire(blocking=False):
            raise LaunchError("another start is still running; wait for it to finish")
        try:
            now = self._clock()
            self._starts = [t for t in self._starts if now - t < 3600]
            room = STARTS_PER_HOUR - len(self._starts)
            if len(plans) > room:
                raise LaunchError(f"{len(plans)} trials, but only {room} more jobs may be started from this page this hour; use fewer trials, or run "
                                  f"python -m bhaskera.launcher.sweep submit in the terminal")
            self._guard(now)
            self._last = now
            env = {k: v for k, v in self._env.items() if k not in ("SKIP_QOS_CHECK", "SKIP_PREFLIGHT", "DRY_RUN")}
            lines: list[str] = []
            result = sweep.submit_pending(spec, out_dir, paths, plans, self.kit, env=env, say=lines.append, submit_cmd=["bash", str(self.kit / "submit.sh")],
                                          runner=lambda cmd, **kw: self._run(cmd, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL, **kw))
            self._starts += [now] * len(result["queued"])
            if self.after_change:
                self.after_change()
            text = listing + "\n" + "\n".join(lines)
            if result["error"]:
                return {"ok": False, "job": None, "dry": False, "output": (text + "\n" + result["error"])[-6000:]}
            if result["waiting"]:
                text += (f"\n\n{result['waiting']} trial(s) are waiting for room in the partition. Press Start again when some of your jobs finish: "
                         "it continues with the rest.")
            jobs = [re.search(r"\d+", line).group(0) for _t, line in result["queued"]]
            return {"ok": bool(result["queued"]) and not result["failed"], "job": jobs[0] if jobs else None, "jobs": jobs, "dry": False, "output": text[-6000:]}
        finally:
            self._lock.release()

    def download_target(self, form: dict) -> dict:
        """{"path", "name"} of a folder the page lists, for "Download": a dataset version or a model folder. Raises
        LaunchError for anything else, so a ticket never names a path the user did not see on the page."""
        what = form.get("what")
        if what == "data":
            name, version = str(form.get("name") or ""), str(form.get("version") or "")
            for d in self._datasets():
                for v in d["versions"]:
                    if d["name"] == name and str(v["version"]) == version and os.path.exists(v["path"]):
                        return {"path": v["path"], "name": f"{name}-v{version}"}
            raise LaunchError("that dataset version is not on the list, or its files are gone")
        if what == "model":
            path = str(form.get("path") or "")
            for m in self._model_dirs():
                if m["path"] == path and os.path.isdir(path):
                    return {"path": path, "name": m["name"]}
            raise LaunchError("that model folder is not on the list, or it is gone")
        raise LaunchError("download a dataset version or a model folder")

    def _datasets(self) -> list[dict]:
        try:
            out = dataversions.listing()
        except Exception:
            return []
        for d in out:
            for v in d["versions"]:
                v["deletable"] = self._data_may_delete(v, out)
        return out

    def _data_may_delete(self, v: dict, listing: list) -> bool:
        """Files of a dataset version that Delete may remove: inside your run folder (below data/, never a top folder), yours,
        and not the files of another registered version."""
        try:
            r = Path(v["path"]).resolve()
            kit = self.kit.resolve() if self.kit else None
            if not kit or kit not in r.parents or r.parent == kit or not r.exists() or r.stat().st_uid != os.getuid():
                return False
            if (r / "submit.sh").exists():
                return False
            for d in listing:
                for x in d["versions"]:
                    if x is v or (x.get("version") == v.get("version") and x.get("hash") == v.get("hash") and x.get("path") == v.get("path")):
                        continue
                    o = Path(x["path"]).resolve()
                    if o == r or r in o.parents or o in r.parents:
                        return False
            return True
        except (OSError, KeyError):
            return False

    def _data_delete(self, name, version) -> dict:
        """Delete a dataset version: its files when they are yours inside the run folder, else only its entry (the files stay)."""
        import shutil
        v = dataversions.get(dataversions._check_name(name), version)
        listing = dataversions.listing()
        mine = next((x for d in listing if d["name"] == name for x in d["versions"] if x["version"] == v["version"]), v)
        if not self._data_may_delete(mine, listing):
            dataversions.remove(name, v["version"])
            return {"ok": True, "name": name, "version": v["version"], "removed": True, "deleted": False, "path": v["path"],
                    "why": "the files are outside your run folder or shared, so only the entry was removed"}
        busy = self._jobs_using(v["path"])
        if busy:
            raise LaunchError(f"job {busy[0]} is using these files: stop it first")
        p = Path(v["path"])
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
        dataversions.remove(name, v["version"])
        downloads.forget_record(str(p))
        self.forget_options()
        return {"ok": True, "name": name, "version": v["version"], "removed": True, "deleted": True, "path": str(p)}

    def _data(self, form: dict) -> dict:
        """Dataset versions: list, register (fingerprints in the background), verify, forget one version."""
        action = form.get("action")
        try:
            if action == "list":
                return {"ok": True, "datasets": dataversions.listing()}
            if action == "add":
                dataversions._check_name(form.get("name"))
                root = str(dataversions._folder(form.get("path")))
                if form.get("tokenized") is True:
                    _check_tokenized_cache(root)
                parts, warn = self._data_parts(root, form)
                return {"ok": True, "task": self.downloads.hash_dataset(form.get("name"), root, form.get("note") or "", parts=parts),
                        "parts": parts, "warning": warn}
            if action == "verify":
                return {"ok": True, **dataversions.available(dataversions._check_name(form.get("name")), form.get("version"))}
            if action == "remove":
                return {"ok": True, **dataversions.remove(form.get("name"), form.get("version"))}
            if action == "delete":
                return self._data_delete(form.get("name"), form.get("version"))
            if action == "edit":
                return {"ok": True, **dataversions.edit(form.get("name"), form.get("version"), form.get("new_name"), form.get("note"), form.get("label"))}
            if action == "rows":
                return {"ok": True, **self._data_rows(form)}
        except (dataversions.DataError, downloads.DownloadError) as e:
            raise LaunchError(str(e))
        raise LaunchError("unknown action for datasets")

    @property
    def uploads(self):
        """Files sent from the user's computer through the page; they land in the run folder (see uploads.py)."""
        if getattr(self, "_uploads", None) is None:
            if self.kit is None:
                raise LaunchError("there is no run folder to upload into")
            from .uploads import Uploads
            self._uploads = Uploads(Path(self.kit))
        return self._uploads

    def _upload(self, form: dict) -> dict:
        """An upload from the page: begin (check and make room), status (what has arrived), finish (move and register), cancel.
        The file pieces themselves go to /api/upload."""
        from .uploads import UploadError
        action = form.get("action")
        try:
            if action == "begin":
                return {"ok": True, **self.uploads.begin(form.get("what"), form.get("name"), form.get("files"), form.get("note") or "")}
            if action == "status":
                return {"ok": True, **self.uploads.status(form.get("id"))}
            if action == "cancel":
                return {"ok": True, **self.uploads.cancel(form.get("id"))}
            if action == "finish":
                man = self.uploads.finish(form.get("id"))
                if man["kind"] == "model":
                    try:
                        self._model_dir_add({"path": man["path"], "name": "", "note": man.get("note") or ""})
                    except LaunchError as e:
                        raise LaunchError(f"the files are in {man['path']}, but it could not be added to Models: {e}")
                    marks = self._model_marks()
                    if man["path"] in marks:
                        marks[man["path"]]["uploaded"] = True
                        self._save_marks(marks)
                    return {"ok": True, "kind": "model", "path": man["path"], "name": man["name"]}
                try:
                    unpacked = dataparts.unpack_archives(man["path"])
                except (dataparts.PartsError, OSError, EOFError) as e:
                    raise LaunchError(f"the files are in {man['path']}, but an archive could not be unpacked: {e}")
                except Exception as e:                        # zipfile.BadZipFile, tarfile.TarError
                    raise LaunchError(f"the files are in {man['path']}, but an archive could not be unpacked: {e}")
                parts, warn = self._data_parts(man["path"], form)
                if unpacked:
                    warn = (warn + " " if warn else "") + "Unpacked " + ", ".join(unpacked) + "."
                task = self.downloads.hash_dataset(man["name"], man["path"], man.get("note") or "", source={"type": "upload"}, parts=parts)
                return {"ok": True, "kind": "data", "path": man["path"], "name": man["name"], "task": task, "parts": parts, "warning": warn}
        except (UploadError, dataversions.DataError, downloads.DownloadError) as e:
            raise LaunchError(str(e))
        raise LaunchError("unknown action for uploads")

    def _data_parts(self, root: str, form: dict) -> tuple[Optional[dict], str]:
        """The training, validation and test parts of a dataset being added: named by the user (val_path, test_path), found by
        their file names, and the missing ones split off the training rows when asked (hold_val, hold_test, in %).
        Returns (parts or None, a warning when a split could not be made)."""
        try:
            parts = dataparts.find(root)
        except dataparts.PartsError:
            return None, ""
        for key, what in (("val", "validation"), ("test", "test")):
            given = form.get(key + "_path")
            if given:
                p = Path(str(given)).expanduser()
                if not p.is_absolute() or not p.exists():
                    raise LaunchError(f"the {what} data {given} must be a full path that exists")
                parts[key] = str(p.resolve())
                if Path(parts["train"]) == Path(root) and p.resolve().is_relative_to(Path(root)):
                    raise LaunchError(f"the {what} data is inside {root}, which is all training data here: give the training file or folder "
                                      f"as the data, or name the parts train, validation and test")
        warn = ""
        if form.get("hold_val") or form.get("hold_test"):
            try:
                parts = dataparts.hold_out(parts, root, form.get("hold_val"), form.get("hold_test"))
            except dataparts.PartsError as e:
                warn = f"Not split: {e}"
            except OSError as e:
                warn = f"Not split: {e}"
        return parts, warn

    def data_media(self, name: str, version: str, row: str, column: str) -> dict:
        """One picture, sound or video of a registered data version, for the row viewer. It is read in a child process and written
        to a private temporary file: {"path", "mime", "name"}. The caller sends the file and removes the folder ("dir")."""
        import shutil
        import tempfile
        v = dataversions.get(dataversions._check_name(name), version)
        try:
            number = int(row)
        except (TypeError, ValueError):
            raise LaunchError("row is a whole number")
        if number < 1 or not column or len(column) > 200:
            raise LaunchError("no such cell")
        if not Path(v.get("path") or "").exists():
            raise LaunchError(f"the folder of {v['name']} v{v['version']} is missing")
        from . import peek
        tmp = tempfile.mkdtemp(prefix="exaai-media-")           # mode 700: only this user can read it
        out = Path(tmp) / "media"
        try:
            with _MEDIA_SLOTS:                                   # a page of thumbnails: at most a few readers at once on the login node
                got = peek.media(v["path"], number, column, str(out))
        except peek.PeekError as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise LaunchError(str(e))
        return {"path": str(out), "dir": tmp, "mime": got["mime"], "name": got["name"]}

    def _data_rows(self, form: dict) -> dict:
        """A page of records from a registered data version, for viewing: at most 50 rows, long values cut short (read in a child process)."""
        v = dataversions.get(dataversions._check_name(form.get("name")), form.get("version"))
        try:
            start = max(0, int(form.get("offset") or 0))
            count = min(50, max(1, int(form.get("limit") or 20)))
        except (TypeError, ValueError):
            raise LaunchError("offset and limit are whole numbers")
        if not Path(v.get("path") or "").exists():
            raise LaunchError(f"the folder of {v['name']} v{v['version']} is missing: {v.get('path')}")

        from . import peek
        try:
            got = peek.rows(v["path"], start, count)
        except peek.PeekError as e:
            raise LaunchError(str(e))
        rows, columns, more = got["rows"], got["columns"], got["more"]
        return {"name": v["name"], "version": v["version"], "offset": start, "columns": columns, "rows": rows, "more": more, "total": v.get("rows")}

    def _download(self, form: dict) -> dict:
        """Download a model or dataset from Hugging Face into a folder: preview, start, cancel, status."""
        action = form.get("action")
        try:
            if action == "preview":
                return {"ok": True, "preview": downloads.preview(form.get("what"), form.get("repo"), form.get("revision"), self._env)}
            if action == "start":
                return {"ok": True, "task": self.downloads.start_download(form.get("what"), form.get("repo"), form.get("revision"), form.get("target"),
                                                                         confirm_large=form.get("confirm_large") is True, name=form.get("name") or "",
                                                                         label=form.get("label") or ""), "tasks": self.downloads.tasks()}
            if action == "cancel":
                return {"ok": True, "task": self.downloads.cancel(form.get("id") or None), "tasks": self.downloads.tasks()}
            if action == "status":
                return {"ok": True, "task": self.downloads.status(), "tasks": self.downloads.tasks()}
            if action == "clear":
                return {"ok": True, "task": {"state": "idle"}, "tasks": self.downloads.clear(form.get("id") or None)}
        except (downloads.DownloadError, dataversions.DataError) as e:
            raise LaunchError(str(e))
        raise LaunchError("unknown action for downloads")

    def _hf(self, form: dict) -> dict:
        """Sign in to Hugging Face with a key (kept for this user only), sign out, or say who is signed in. The key is never returned."""
        action = form.get("action")
        try:
            if action == "login":
                return {"ok": True, **downloads.sign_in(form.get("key"), self._env)}
            if action == "logout":
                return {"ok": True, **downloads.sign_out(self._env)}
            if action == "status":
                return {"ok": True, **downloads.auth_status(self._env)}
        except downloads.DownloadError as e:
            raise LaunchError(str(e))
        raise LaunchError("unknown action for Hugging Face access")

    def _hide_jobs(self, form: dict) -> dict:
        """Take ended jobs off the Jobs page. Nothing is cancelled or deleted: Slurm, the logs and MLflow keep everything."""
        ids = form.get("ids")
        if form.get("action") != "remove" or not isinstance(ids, list) or not ids or len(ids) > 500 or not all(isinstance(i, (str, int)) and str(i).isdigit() for i in ids):
            raise LaunchError("choose the jobs to remove from the list")
        from .hub_state import hide_jobs
        n = hide_jobs([str(i) for i in ids])
        if self.after_change:
            self.after_change()
        return {"ok": True, "removed": n}

    def _model_version_edit(self, form: dict) -> dict:
        """Take a registered model version off the page. MLflow keeps the version and its adapter files; a tag only hides it,
        so `mlflow` tools can bring it back. Only versions ExaAI registered."""
        name, ver = form.get("name"), str(form.get("version") or "")
        if form.get("action") != "remove":
            raise LaunchError("unknown action")
        if not isinstance(name, str) or not name or len(name) > 200 or not ver.isdigit():
            raise LaunchError("choose the model version to remove")
        if not any(m["name"] == name and any(str(v["version"]) == ver for v in m["refs"]) for m in self._models()):
            raise LaunchError(f"{name} v{ver} is not one of your ExaAI models")
        from . import mlflow_child, register
        try:                                      # in a short-lived process: the page itself never loads MLflow (mlflow_child.py)
            mlflow_child.call(self._store or register._store_default(), "tag_version", name=name, version=ver, key=HIDDEN_TAG, value="1")
        except mlflow_child.MlflowChildError as e:
            raise LaunchError(f"could not remove {name} v{ver}: {str(e)[:160]}")
        self.refresh_models()
        if self.after_change:
            self.after_change()
        return {"ok": True, "removed": name, "version": ver}

    def _remove_runs(self, form: dict) -> dict:
        """Take runs off the page: MLflow marks them deleted (they can be restored with `mlflow` tools). Only ExaAI's own runs that are not
        running; never another tool's run, and never one whose job is still alive."""
        ids = form.get("runs")
        if not isinstance(ids, list) or not ids or len(ids) > 500 or not all(isinstance(i, str) and RUN_ID.match(i) for i in ids):
            raise LaunchError("choose the runs to remove")
        known = {r["run_id"]: r for r in self._runs()}
        from . import mlflow_child, register
        removed, skipped, chosen = [], [], []
        for i in dict.fromkeys(ids):
            r = known.get(i)
            if r is None:
                skipped.append({"run_id": i, "reason": "not one of your ExaAI runs"})
            elif r.get("status") == "RUNNING" and not r.get("stale"):
                skipped.append({"run_id": i, "reason": "still running"})
            else:
                chosen.append(i)
        if chosen:
            try:                                  # in a short-lived process: the page itself never loads MLflow (mlflow_child.py)
                out = mlflow_child.call(self._store or register._store_default(), "delete_runs", runs=chosen)
                removed = [i for i in chosen if i in out.get("done", [])]
                skipped += [{"run_id": i, "reason": out.get("failed", {}).get(i, "not removed")} for i in chosen if i not in removed]
            except mlflow_child.MlflowChildError as e:
                skipped += [{"run_id": i, "reason": str(e)[:120]} for i in chosen]
        if removed and self.after_change:
            self.after_change()
        return {"ok": True, "removed": len(removed), "skipped": skipped}

    def _check_disk(self, recipe: Path) -> None:
        """Before training: room for the checkpoints where the recipe saves them, and for logs and results in the run folder."""
        try:
            diskguard.floor(self.kit)
        except diskguard.DiskError as e:
            raise LaunchError(str(e))
        try:
            import yaml
            raw = yaml.safe_load(recipe.read_text()) or {}
        except Exception:
            return
        ck, model = raw.get("checkpoint") or {}, (raw.get("model") or {}).get("name")
        if ck.get("enabled", True) and ck.get("save_dir") and isinstance(model, str) and "<" not in model:
            try:
                one, _ = diskguard.checkpoint_need(model, int(ck.get("keep_last_n", 2) or 0), full=not (raw.get("lora") or {}).get("enabled", False))
                diskguard.require(ck["save_dir"], one, "the checkpoints of this run")
            except diskguard.DiskError as e:
                raise LaunchError(str(e) + " Change the folder in the recipe (checkpoint: save_dir), or turn checkpoints off.")

    def _check_data(self, recipe: Path) -> None:
        """Refuse to train on data that changed after it was registered: say which version it was and what to do."""
        try:
            import yaml
            doc = yaml.safe_load(recipe.read_text()) or {}
            data = doc.get("data") or {}
            model = str((doc.get("model") or {}).get("name") or "")
        except Exception:
            return
        from bhaskera import datamix, vocab
        try:
            folders = datamix.train_paths(data)
            if data.get("mix"):
                datamix.check_together(folders)
        except datamix.MixError as e:
            raise LaunchError(str(e))
        for p in [*folders, data.get("val_tokenized_path")]:
            # data prepared for a model with another vocabulary: refused before the queue, not found on the GPU after it
            meta = Path(p) / "metadata.json" if isinstance(p, str) and "<" not in p else None
            if meta is not None and model and meta.is_file():
                try:
                    made_with = str(json.loads(meta.read_text()).get("model_name") or "")
                except (OSError, ValueError):
                    made_with = ""
                problem = vocab.data_problem(p, made_with, model) if made_with else None
                if problem:
                    raise LaunchError(problem)
            v = dataversions.for_path(p) if isinstance(p, str) and "<" not in p else None
            if v and v["status"] == "changed":
                raise LaunchError(f"the data in {p} has changed since it was registered as {v['name']} v{v['version']}. Register it again to get a new version "
                                  "(Train, Data), or restore the files, so that the run records exactly what it trained on.")

    def _recipe_files(self) -> list[Path]:
        if not self.kit:
            return []
        return [f for d in recipe_dirs(self.kit, self._env) for f in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml")))]

    def _caches(self) -> list[dict]:
        """Tokenised data already made, found in the cache folders the recipes use and next to submit.sh."""
        try:
            from . import recipes
            shared = recipes.shared_folders(self._env, "data")
            extra = [p for p in (self._env.get("BHASKERA_CACHE") or "").split(":") if p] + [str(p) for p in shared]
            found = recipes.find_caches(recipes.cache_folders(self.kit, self._recipe_files(), extra))
            roots = [str(p.resolve()) for p in shared]
            for c in found:
                c["shared"] = any(str(Path(c["path"]).resolve()).startswith(r + os.sep) for r in roots)
            shared_keys = {(c["name"], c["rows"], c["seq_len"]) for c in found if c["shared"]}
            kept = [c for c in found if c["shared"] or (c["name"], c["rows"], c["seq_len"]) not in shared_keys]      # a cache's name is a hash of its content
            for c in kept:
                v = dataversions.for_path(c["path"], fresh=False)
                if v:
                    c["data_version"] = {"name": v["name"], "version": v["version"], "status": v["status"]}
            return kept
        except Exception:
            return []

    def _model_catalog(self) -> list[dict]:
        """The base models to choose from: those shared on this cluster, those your own recipes use, downloaded and merged ones."""
        try:
            from . import recipes
            mine = recipes.suggested_models(self._recipe_files())
            extra = downloads.downloaded_models() + [e["path"] for e in self._exports()] + [e["path"] for e in self._added_dirs()]
            return recipes.model_catalog(recipes.shared_folders(self._env, "models"), mine + [m for m in extra if m not in mine])
        except Exception:
            return []

    def _exports(self) -> list[dict]:
        """Models merged with Export (exports/<name> in the run folder), newest first."""
        out = []
        root = self.kit / "exports" if self.kit else None
        if not root or not root.is_dir():
            return out
        for d in root.iterdir():
            try:
                if not (d / "config.json").is_file():
                    continue
                info = {}
                if (d / "export_info.json").is_file():
                    info = json.loads((d / "export_info.json").read_text())
                size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                out.append({"name": d.name, "path": str(d), "bytes": size, "date": int(d.stat().st_mtime), "source": "merged",
                            "base": Path(str(info.get("base_model") or "")).name, "adapter": str(info.get("adapter") or ""),
                            "run": str(info.get("run") or "") or next(iter(re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", str(info.get("adapter") or ""))), "")})
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda e: -e["date"])

    def _model_marks(self) -> dict:
        try:
            data = json.loads((paths.state_dir() / "model_folders.json").read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _added_dirs(self) -> list[dict]:
        """Model folders added by hand with "Add a model folder" (kept in model_folders.json)."""
        out = []
        for path, m in self._model_marks().items():
            if isinstance(m, dict) and m.get("added") and Path(path).is_dir():
                out.append({"name": Path(path).name, "path": path, "bytes": m.get("bytes") or 0, "date": m.get("date") or 0, "source": "upload" if m.get("uploaded") else "folder"})
        return out

    def _model_dir_add(self, form: dict) -> dict:
        """Put a model folder that is already on the cluster on the Models page, or bring back one that was removed."""
        raw = form.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise LaunchError("give the path of the model folder")
        d = Path(os.path.expanduser(raw.strip()))
        if not d.is_absolute():
            raise LaunchError("give the full path of the folder, starting with / or ~")
        if not d.is_dir():
            raise LaunchError(f"{d} is not a folder you can read")
        from .uploads import model_files_problem
        why = model_files_problem([p.name for p in d.iterdir() if p.is_file()])
        if why:
            raise LaunchError(f"{d}: {why}")
        name, note = form.get("name") or "", form.get("note") or ""
        if not isinstance(name, str) or len(name) > 64 or any(ord(c) < 32 for c in name):
            raise LaunchError("the name is at most 64 characters on one line")
        if not isinstance(note, str) or len(note) > 2000:
            raise LaunchError("the note is text of at most 2000 characters")
        path = str(d)
        marks = self._model_marks()
        mark = dict(marks.get(path) or {})
        mark.pop("hidden", None)
        if name.strip():
            mark["name"] = name.strip()
        if note.strip():
            mark["note"] = note.strip()
        if path not in {m["path"] for m in self._model_dirs(all_=True)} or mark.get("added"):
            try:
                size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and ".cache" not in f.relative_to(d).parts)
            except OSError:
                size = 0
            mark.update(added=True, bytes=size, date=int(time.time()))
        marks[path] = mark
        self._save_marks(marks)
        return {"ok": True, "path": path, "name": mark.get("name") or d.name}

    def _save_marks(self, marks: dict) -> None:
        f = paths.state_dir() / "model_folders.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(marks, indent=1))
        tmp.replace(f)
        self.forget_options()

    def _model_dir_edit(self, form: dict) -> dict:
        """Name and note of a downloaded or merged model, or take it off the list (its files stay). Kept per user in model_folders.json."""
        if form.get("action") == "add":
            return self._model_dir_add(form)
        path = form.get("path")
        known = {m["path"] for m in self._model_dirs(all_=True)}
        if not isinstance(path, str) or path not in known:
            raise LaunchError("that model folder is not on the list")
        marks = self._model_marks()
        mark = dict(marks.get(path) or {})
        action = form.get("action")
        if action == "edit":
            name, note = form.get("name"), form.get("note")
            if not isinstance(name, str) or not name.strip() or len(name) > 64 or any(ord(c) < 32 for c in name):
                raise LaunchError("the name is 1 to 64 characters on one line")
            if note is not None and (not isinstance(note, str) or len(note) > 2000):
                raise LaunchError("the note is text of at most 2000 characters")
            mark.update(name=name.strip(), note=(note or "").strip())
        elif action == "remove":
            mark["hidden"] = True
        elif action == "details":
            return {"ok": True, **self._model_details(Path(path))}
        elif action == "delete":
            return self._model_delete(Path(path), form.get("confirm"))
        else:
            raise LaunchError("unknown action for model folders")
        marks[path] = mark
        self._save_marks(marks)
        return {"ok": True, "path": path, **mark}

    def _model_details(self, d: Path) -> dict:
        """What a model folder holds, from its config.json, weight index, README and (merged ones) export_info.json."""
        def read(name):
            try:
                return json.loads((d / name).read_text())
            except (OSError, ValueError):
                return {}
        cfg = read("config.json")
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        files = [f for f in d.rglob("*") if f.is_file() and ".cache" not in f.relative_to(d).parts]
        weights = [f for f in files if f.suffix in (".safetensors", ".bin")]
        wbytes = sum(f.stat().st_size for f in weights)
        dtype = str(cfg.get("torch_dtype") or text.get("torch_dtype") or cfg.get("dtype") or "")
        per = {"bfloat16": 2, "float16": 2, "float32": 4}.get(dtype, 2)
        lic = ""
        try:
            head = (d / "README.md").read_text(errors="replace")[:4000]
            m = re.search(r"^license:\s*(\S+)", head, re.M)
            lic = m.group(1) if m else ""
        except OSError:
            pass
        out = {"architecture": ", ".join(cfg.get("architectures") or []) or cfg.get("model_type", ""), "model_type": cfg.get("model_type", ""),
               "params_b": round(wbytes / per / 1e9, 2) if wbytes else None, "dtype": dtype,
               "context": text.get("max_position_embeddings"), "layers": text.get("num_hidden_layers"), "hidden": text.get("hidden_size"),
               "vocab": text.get("vocab_size"), "experts": text.get("num_experts") or text.get("num_local_experts"),
               "multimodal": any(k in cfg for k in ("vision_config", "audio_config")), "files": len(files), "weight_files": len(weights),
               "bytes": sum(f.stat().st_size for f in files), "license": lic, "path": str(d), "deletable": self._may_delete(d)}
        info = read("export_info.json")
        if info:
            out["merged"] = {"base": info.get("base_model", ""), "adapter": info.get("adapter", ""), "rank": info.get("rank"), "alpha": info.get("alpha")}
        return out

    def _may_delete(self, d: Path) -> bool:
        try:
            r = d.resolve()
            if not (r / "config.json").is_file():
                return False
            if self.kit and r != self.kit.resolve() and self.kit.resolve() in r.parents:
                return True
            # a model folder added from elsewhere: only one you own, in a folder you can write, never an install or top-level folder
            from . import pathhint
            hidden = [Path(h).resolve() for h in pathhint.hidden_roots(self._env)]
            home = Path.home().resolve()
            return any(Path(e["path"]).resolve() == r for e in self._added_dirs()) \
                and r.stat().st_uid == os.getuid() and os.access(r.parent, os.W_OK) and len(r.parts) > 3 and r != home \
                and not any(h == r or h in r.parents for h in hidden)
        except OSError:
            return False

    def _model_delete(self, d: Path, confirm) -> dict:
        """Delete a model folder inside the run folder, after its folder name was typed. Never a shared or outside folder."""
        import shutil
        if not self._may_delete(d):
            raise LaunchError(f"{d} cannot be deleted here: only model folders of your own (in your run folder, or added by you) can be")
        if confirm != d.name:
            raise LaunchError(f"type the folder name ({d.name}) to confirm")
        busy = [j for j in self._jobs_using(str(d))]
        if busy:
            raise LaunchError(f"job {busy[0]} is using this model: stop it first")
        shutil.rmtree(d)
        marks = self._model_marks()
        if str(d) in marks:
            del marks[str(d)]
            (paths.state_dir() / "model_folders.json").write_text(json.dumps(marks, indent=1))
        downloads.forget_record(str(d))
        self.forget_options()
        return {"ok": True, "deleted": str(d)}

    def _jobs_using(self, path: str) -> list[str]:
        """Your running or queued jobs whose command line names this folder (best effort; empty when Slurm cannot be asked)."""
        try:
            out = subprocess.run(["squeue", "--me", "-h", "-o", "%i|%o"], capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [ln.split("|", 1)[0] for ln in out.splitlines() if path in ln]

    def _shared_model_dirs(self) -> list[dict]:
        """The models shared on this cluster, for the Models page: everybody can use them, nobody needs to download them again."""
        try:
            from . import recipes
            shared = recipes.model_catalog(recipes.shared_folders(self._env, "models"), [])
        except Exception:
            return []
        return [{"name": m["name"], "path": m["path"], "bytes": int(m.get("size_gb", 0) * 1e9), "date": 0, "source": "shared"}
                for m in shared if m.get("group") == "shared"]

    def _model_dirs(self, all_: bool = False) -> list[dict]:
        """Model folders for the Models page: downloaded from Hugging Face, merged with Export, added, and those shared on this cluster."""
        rows = [{"name": Path(r["path"]).name, "path": r["path"], "bytes": r.get("bytes") or 0, "date": r.get("date") or 0, "source": "huggingface",
                 "repo": r.get("repo", "")} for r in downloads.records() if r.get("kind") == "model" and Path(str(r.get("path", ""))).is_dir()]
        marks = self._model_marks()
        out = []
        seen = {e["path"] for e in rows}
        merged = self._exports()
        seen |= {e["path"] for e in merged}
        added = [e for e in self._added_dirs() if e["path"] not in seen]
        seen |= {e["path"] for e in added}
        shared = [e for e in self._shared_model_dirs() if e["path"] not in seen]
        for e in sorted(rows + merged + added, key=lambda e: -(e["date"] or 0)) + sorted(shared, key=lambda e: e["name"].lower()):
            m = marks.get(e["path"]) or {}
            if m.get("hidden") and not all_:
                continue
            out.append({**e, "folder": e["name"], "name": m.get("name") or e["name"], "note": m.get("note", ""),
                        "deletable": e["source"] != "shared" and self._may_delete(Path(e["path"]))})
        return out

    def _model_folders(self) -> list[str]:
        try:
            from . import recipes
            return recipes.suggested_models(self._recipe_files())
        except Exception:
            return []

    def _tasks_dir(self) -> Optional[Path]:
        """The folder with your own tests: $BHASKERA_TASKS_DIR, or the tasks folder next to submit.sh when it exists."""
        d = self._env.get("BHASKERA_TASKS_DIR")
        if d and Path(d).is_dir():
            return Path(d).resolve()
        return (self.kit / "tasks").resolve() if self.kit and (self.kit / "tasks").is_dir() else None

    def _own_tests(self) -> list[str]:
        d = self._tasks_dir()
        names: list[str] = []
        for f in sorted(d.glob("*.yaml")) if d else []:
            try:
                m = re.search(r"^task:\s*([A-Za-z0-9_\-]+)\s*$", f.read_text(), re.M)
            except OSError:
                continue
            if m and m.group(1) not in names:
                names.append(m.group(1))
        return names

    def _evaltask(self, form: dict, dry: bool) -> dict:
        """Write a test of your own (a question/answer JSONL file) into the tasks folder. Quick, so no Slurm job."""
        name = form.get("name")
        if not isinstance(name, str) or not TEST_NAME.match(name):
            raise LaunchError("a test name is letters, digits and _, starting with a letter")
        data = Path(str(form.get("data") or "")).expanduser()
        text = form.get("test_kind") == "text"
        if not data.is_absolute() or not (data.is_file() or (text and data.is_dir())):
            raise LaunchError("the data must be the full path of a " + ("test file or folder" if text else "JSONL file") + " that exists")
        q, a = form.get("question_field") or "question", form.get("answer_field") or "answer"
        if not (isinstance(q, str) and FIELD_NAME.match(q) and isinstance(a, str) and FIELD_NAME.match(a)):
            raise LaunchError("a field name is letters, digits and _")
        if name in self._own_tests():
            raise LaunchError(f"a test called {name} exists already: pick another name")
        folder = self._tasks_dir() or (self.kit / "tasks")
        if dry:
            return {"ok": True, "job": None, "dry": True, "output": f"Looks fine: {name} would be written to {folder}"}
        cmd = [sys.executable, "-m", "bhaskera.launcher.evaluate", "init-task", "--name", name, "--data", str(data.resolve()),
               "--question-field", q, "--answer-field", a, "--out", str(folder)] + (["--kind", "text"] if text else [])
        try:
            done = self._run(cmd, cwd=str(self.kit), env={k: v for k, v in self._env.items()}, capture_output=True, text=True, timeout=60,
                             stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "job": None, "dry": False, "output": "writing the test took too long; try again"}
        return {"ok": done.returncode == 0, "job": None, "dry": False, "output": ((done.stdout or "") + (done.stderr or "")).strip()[-2000:], "test": name}

    def _starters(self) -> list[dict]:
        """The ready-made configs shipped with ExaAI (configs/text, configs/multimodal), to start a custom recipe from."""
        out = []
        for base in self._starter_dirs():
            for f in sorted(base.glob("*/*.yaml")):
                if f.parent.name in ("text", "multimodal"):
                    out.append({"file": f"{f.parent.name}/{f.name}", "label": f"{f.parent.name}/{f.stem}", "tokenize": f.stem.startswith("tokenize")})
            if out:
                break
        return out

    def _starter_dirs(self) -> list[Path]:
        dirs = []
        if self._env.get("BHASKERA_DIR"):
            dirs.append(Path(self._env["BHASKERA_DIR"]) / "configs")
        if self.kit:
            dirs += [self.kit.parent / "configs", self.kit / "configs"]
        return [d for d in dirs if d.is_dir()]

    def _schema(self) -> list[dict]:
        try:
            from . import recipes
            return recipes.schema()
        except Exception:
            return []

    def _recipe_text(self, base) -> str:
        """The text of a starter ('starter:text/fsdp.yaml') or of one of your recipes ('recipe:name.yaml'), to edit in the Custom box."""
        if not isinstance(base, str) or ":" not in base:
            raise LaunchError("pick what to start from")
        what, name = base.split(":", 1)
        if what == "starter" and re.fullmatch(r"(text|multimodal)/[A-Za-z0-9_.\-]{1,80}\.ya?ml", name):
            for d in self._starter_dirs():
                if (d / name).is_file():
                    return (d / name).read_text()
        elif what == "recipe" and RECIPE_FILE.match(name):
            for d in recipe_dirs(self.kit, self._env):
                if (d / name).is_file():
                    return (d / name).read_text()
        raise LaunchError("that one is not in the list")

    def _recipe(self, form: dict, dry: bool) -> dict:
        """Write recipes/<name>.yaml from a few choices (dry: only show it). It is loaded with the training job's own loader first."""
        from . import recipes
        if form.get("action") == "show":
            return {"ok": True, "job": None, "dry": True, "output": self._recipe_text(form.get("base"))}
        try:
            recipe = recipes.build(form, self.kit)
            text = recipes.render(recipe)
            recipes.validate(text)
            name = form["name"]
            if dry:
                ck = recipe.get("checkpoint") or {}
                line = ""
                if ck.get("enabled"):
                    one, allk = diskguard.checkpoint_need(recipe["model"]["name"], int(ck.get("keep_last_n", 0) or 0), full=not (recipe.get("lora") or {}).get("enabled", False))
                    line = diskguard.note(ck["save_dir"], one, allk, int(ck.get("keep_last_n", 0) or 0))
                return {"ok": True, "job": None, "dry": True, "output": (f"# {line}\n" if line else "") + text, "recipe": f"{name}.yaml"}
            path = recipes.write(recipe_dirs(self.kit, self._env)[0] if recipe_dirs(self.kit, self._env) else self.kit / "recipes", name, text)
        except recipes.RecipeError as e:
            raise LaunchError(str(e))
        return {"ok": True, "job": None, "dry": False, "output": f"Wrote {path.name} in {path.parent}", "recipe": path.name}

    def _tokenize(self, form: dict, dry: bool) -> dict:
        """Write a tokenising recipe for raw data and submit it as a CPU job (`./submit.sh tokenize`)."""
        from . import recipes
        for key in ("train", "val"):
            f = form.get(key)
            if isinstance(f, str) and f and Path(f).is_dir() and (Path(f) / "submit.sh").is_file():
                raise LaunchError(f"{f} is a run folder (recipes, logs and every dataset in it), not one dataset: give the data folder or file "
                                  f"inside it, for example {f.rstrip('/')}/data/<name>")
        try:
            diskguard.floor(self.kit, "the prepared data and logs")
            raw = sum(os.path.getsize(f) for f in (form.get("train"), form.get("val")) if isinstance(f, str) and f and os.path.isfile(f))
            diskguard.require(self.kit / "cache", max(raw * 2, 0), "the prepared data")
        except diskguard.DiskError as e:
            raise LaunchError(str(e))
        try:
            filename, text = recipes.tokenize_recipe(form, self.kit)
            if dry:
                return {"ok": True, "job": None, "dry": True, "output": text}
            folder = recipe_dirs(self.kit, self._env)[0] if recipe_dirs(self.kit, self._env) else self.kit / "recipes"
            path = recipes.write(folder, filename[:-5], text)
        except recipes.RecipeError as e:
            raise LaunchError(str(e))
        now = self._clock()
        if not self._lock.acquire(blocking=False):
            raise LaunchError("another start is still running; wait for it to finish")
        try:
            self._guard(now)
            self._last = now
            env = {k: v for k, v in self._env.items() if k not in ("SKIP_QOS_CHECK", "SKIP_PREFLIGHT", "DRY_RUN")}
            done = self._run(["bash", str(self.kit / "submit.sh"), "tokenize", str(path)], cwd=str(self.kit), env=env, capture_output=True,
                             text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
            out = ((done.stdout or "") + (done.stderr or "")).strip()
            found = SUBMITTED.search(out)
            if done.returncode == 0 and found:
                self._starts.append(now)
                self._remember(found.group(1), ["tokenize", str(path)], {})
            return {"ok": done.returncode == 0 and bool(found), "job": found.group(1) if found else None, "dry": False, "output": out[-3000:]}
        finally:
            self._lock.release()

    def _cancel(self, form: dict, dry: bool) -> dict:
        """Cancel one of the user's own ExaAI jobs (training, chat server, benchmark): `scancel <job>`. Never another job."""
        job = form.get("job")
        if not isinstance(job, str) or not re.fullmatch(r"\d{1,12}", job):
            raise LaunchError("pick a job from the list")
        mine = {str(j["id"]): j for j in (self._jobs() if self._jobs else []) if str(j.get("comment", "")).startswith("bhaskera")}
        if job not in mine:
            raise LaunchError("that is not one of your running ExaAI jobs, or it has already ended")
        if dry:
            return {"ok": True, "job": job, "dry": True, "output": f"Job {job} ({mine[job].get('name', '')}) would be cancelled"}
        try:
            done = self._run(["scancel", job], cwd=str(self.kit), env=dict(self._env), capture_output=True, text=True, timeout=30,
                             stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "job": job, "dry": False, "output": f"could not run scancel: {e}"}
        return {"ok": done.returncode == 0, "job": job, "dry": False,
                "output": ((done.stdout or "") + (done.stderr or "")).strip()[-1000:] or f"job {job} cancelled"}

    def _stopped(self) -> list[dict]:
        """Runs that stopped half way (failed, killed, or no longer writing) and know their Slurm job."""
        # A job cancelled or killed by Slurm cannot tell MLflow: its run still says RUNNING. When its job is no longer in the queue it has
        # stopped too, and can be resumed at once (not only after it has been silent long enough to count as stalled).
        live = {str(j.get("id")) for j in self._jobs()} if self._jobs else None
        out = []
        for r in self._runs():
            if not r.get("job"):
                continue
            gone = live is not None and r["status"] == "RUNNING" and str(r["job"]) not in live
            if r["status"] in ("FAILED", "KILLED") or r.get("stale") or gone:
                out.append({"run_id": r["run_id"], "name": r["name"], "status": "STALLED" if r.get("stale") else ("STOPPED" if gone else r["status"])})
        return out

    def resume_info(self, run_id: str) -> dict:
        """What a stopped run left behind (recipe, nodes, time, checkpoints) and whether it can be resumed."""
        if not isinstance(run_id, str) or not RUN_ID.match(run_id) or run_id not in {r["run_id"] for r in self._stopped()}:
            raise LaunchError("pick a stopped run from the list")
        from . import resume
        try:
            info = (self._describe or resume.describe)(self._store or resume._store_default(), run_id)
        except resume.ResumeError as e:
            return {"run_id": run_id, "resumable": False, "why": str(e), "steps": []}
        return {k: info[k] for k in ("run_id", "name", "status", "recipe", "nodes", "hours", "steps", "latest", "max_steps", "resumable", "why")}

    def _steps(self, run_id: str) -> list[int]:
        """The saved checkpoints (steps) of a run, for the Serve form's checkpoint choice; [] when there are none or the run is unreadable."""
        from . import resume
        try:
            return resume.checkpoint_steps(resume.run_record(self._store or resume._store_default(), run_id)["save_dir"])
        except Exception:
            return []

    def _run_id(self, value) -> str:
        if not isinstance(value, str) or not RUN_ID.match(value):
            raise LaunchError("pick a trained run from the list")
        if value not in {r["run_id"] for r in self._runs() if r.get("has_model", r.get("has_adapter"))}:
            raise LaunchError("that run has no saved model to use")
        return value

    def build(self, form: dict) -> tuple[list[str], dict]:
        """(arguments of submit.sh, extra environment) for a form, or LaunchError."""
        kind = form.get("kind")
        if kind not in KINDS:
            raise LaunchError("choose what to start: training, chat server, benchmark or resume")
        if kind == "train":
            return self._build_train(form)
        if kind == "resume":
            return self._build_resume(form)
        if kind == "restart":
            return self._build_restart(form)
        return self._build_serve_or_eval(kind, form)

    def _build_train(self, form: dict) -> tuple[list[str], dict]:
        recipe = self._recipe_path(form.get("recipe"))
        nodes = _int(form.get("nodes"), "nodes", 1, MAX_NODES)
        hours = _int(form.get("hours"), "hours", 1, MAX_HOURS, required=False)
        self._check_gpus(_describe(recipe), nodes, form)
        self._check_data(recipe)
        self._check_disk(recipe)
        extra = {"BHASKERA_AUTO_RESTART": "0"} if form.get("auto_restart") is False else {}     # on by default (train.sbatch)
        extra.update(self._placement(form, nodes))
        if _context_parallel(recipe) > 1:
            extra["BHASKERA_EXPERIMENTAL"] = "1"            # context parallelism is still marked experimental; choosing it in a recipe is the opt-in
        return [str(recipe), str(nodes)] + ([str(hours)] if hours else []), extra

    def _placement(self, form: dict, nodes: int) -> dict:
        """A partition and node names picked on the page: checked here, passed to submit.sh for this one job."""
        from . import hub_state
        out = {}
        prof = self._profile_for(form)
        if form.get("gpu"):
            out["BHASKERA_GPU"] = prof.gpu
        part = form.get("partition") or ""
        if part:
            if not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", part):
                raise LaunchError("pick a partition from the list")
            rules = sorted(prof.partitions, key=lambda r: r.max_nodes)
            if getattr(prof, "gpu", "") and rules and part not in {r.name for r in rules}:
                raise LaunchError(f"{part} has no {prof.gpu_name or prof.gpu} nodes: pick one of {', '.join(r.name for r in rules)}")
            if rules and part in {r.name for r in rules}:
                low = 1
                for r in rules:
                    if r.name == part:
                        if not low <= nodes <= r.max_nodes:
                            raise LaunchError(f"{part} takes jobs of {low} to {r.max_nodes} nodes; you asked for {nodes}")
                        break
                    low = r.max_nodes + 1
            out["BHASKERA_JOB_PARTITION"] = part
        names = form.get("nodelist") or ""
        if names:
            if not isinstance(names, str) or not re.fullmatch(r"[A-Za-z0-9_.\-\[\],]{1,4000}", names.replace(" ", "")):
                raise LaunchError("node names are letters, digits, - and _, separated by commas (cbgpu[001-004] works too)")
            names = names.replace(" ", "")
            count = len(hub_state.expand_hostlist(names))
            if count > nodes:
                raise LaunchError(f"you named {count} nodes for a job of {nodes}: name at most {nodes}, or raise the node count")
            out["BHASKERA_JOB_NODELIST"] = names
        out.update(_reservation(form))
        return out

    def _launched_file(self) -> Path:
        return self.kit / ".bhaskera" / "launched.json"

    def command_line(self, args: list, extra: dict, dry: bool = False) -> str:
        """The shell line that does what the page just did, to copy into a terminal or a script."""
        import shlex
        env = dict(extra)
        if dry:
            env["DRY_RUN"] = "1"
        pre = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
        return f"cd {shlex.quote(str(self.kit))} && " + (pre + " " if pre else "") + "./submit.sh " + " ".join(shlex.quote(str(a)) for a in args)

    def command_for(self, job: str) -> str:
        """The command a job was started with from this page, or "" when it was not."""
        try:
            rec = json.loads(self._launched_file().read_text()).get(str(job))
        except (OSError, ValueError, AttributeError):
            return ""
        return rec.get("cmd", "") if isinstance(rec, dict) else ""

    def args_for(self, job: str) -> list:
        """The submit.sh arguments a job was started with from this page, or []."""
        try:
            rec = json.loads(self._launched_file().read_text()).get(str(job))
        except (OSError, ValueError, AttributeError):
            return []
        return list(rec.get("args") or []) if isinstance(rec, dict) else []

    def _remember(self, job: str, args: list, extra: dict, cmd: str = "") -> None:
        """What a job was started with: Restart sends a chat server or a benchmark again with it, and the job's panel shows the
        command. The newest 200 are kept."""
        f = self._launched_file()
        try:
            known = json.loads(f.read_text()) if f.is_file() else {}
        except (OSError, ValueError):
            known = {}
        known[job] = {"args": [str(a) for a in args], "extra": {k: str(v) for k, v in extra.items()}, "t": int(time.time()), "cmd": cmd}
        known = dict(sorted(known.items(), key=lambda kv: kv[1].get("t", 0))[-200:])
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(known))
            tmp.replace(f)
        except OSError:
            pass                                          # Restart then says it cannot find the settings; the job itself is fine

    def _restart_same(self, jid: str) -> Optional[tuple[list[str], dict]]:
        try:
            rec = json.loads(self._launched_file().read_text()).get(jid)
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict) or not isinstance(rec.get("args"), list) or not rec["args"] or rec["args"][0] not in RESTARTABLE:
            return None
        return list(rec["args"]), dict(rec.get("extra") or {})

    def _build_restart(self, form: dict) -> tuple[list[str], dict]:
        """The same job again from the start. Training: the recipe its log names, on as many nodes; faulty nodes stay excluded.
        A chat server or a benchmark: the same arguments and settings it was started with from this page."""
        from . import hub_state
        jid = str(form.get("job") or "")
        if not jid.isdigit():
            raise LaunchError("pick an ended job")
        same = self._restart_same(jid)
        if same:
            return same
        job = next((j for j in hub_state.sacct_ended(72) if j["id"] == jid), None)
        if job and job.get("kind") in RESTARTABLE:
            raise LaunchError("this job was not started from this page, so its settings are not known: start it again from Inference or Evaluation")
        if not job or job.get("kind") != "train":
            raise LaunchError("only a job that ended in the last 3 days can be restarted here")
        log = hub_state.ended_log(job)
        config = hub_state.config_path_from_log(hub_state.read_head_tail(log)[0]) if log and log.is_file() else None
        if not config:
            raise LaunchError("the job's log does not name its recipe: start it again from Training")
        args, extra = self._build_train({"recipe": Path(config).name, "nodes": job.get("node_count") or 1, "auto_restart": form.get("auto_restart")})
        from . import resume
        save_dir = _save_dir(Path(args[0]))
        if save_dir and resume.checkpoint_steps(save_dir):
            extra[SET_ASIDE] = save_dir             # training resumes from any checkpoint it finds, so the old ones move aside first
        return args, extra

    def _build_resume(self, form: dict) -> tuple[list[str], dict]:
        run = form.get("run")
        if not isinstance(run, str) or run not in {r["run_id"] for r in self._stopped()}:
            raise LaunchError("pick a stopped run from the list")
        args = ["resume", "--run", run]
        for field, flag, low, high in (("step", "--step", 1, 10_000_000), ("nodes", "--nodes", 1, MAX_NODES), ("hours", "--hours", 1, MAX_HOURS)):
            value = _int(form.get(field), field, low, high, required=False)
            if value:
                args += [flag, str(value)]
        return args, _reservation(form)

    def _build_serve_or_eval(self, kind: str, form: dict) -> tuple[list[str], dict]:
        """A chat server ("serve") or a benchmark ("eval"), of a trained run or of a base model."""
        hours = _int(form.get("hours"), "hours", 1, MAX_HOURS, required=False) or 2
        run = None
        if form.get("model") and kind in ("serve", "eval"):           # a shared or downloaded base model, used as it is
            args = self._base_model_args(kind, form)
        else:
            run = self._run_id(form.get("run"))
            args = [kind, "--run", run]
        if form.get("four_bit") is True:
            args.append("--4bit")
        if kind == "serve":
            args += self._serve_checkpoint_args(form, run)
            args += self._serve_engine_args(form)
        if kind == "eval":
            args += self._eval_args(form)
        extra = {"EVAL_HOURS" if kind == "eval" else "SERVE_HOURS": str(hours)}
        extra.update(self._placement(form, _int(form.get("nodes"), "nodes", 1, MAX_NODES, required=False) or 1))
        if kind == "eval" and self._tasks_dir():
            extra["BHASKERA_TASKS_DIR"] = str(self._tasks_dir())
        return args, extra

    def _base_model_args(self, kind: str, form: dict) -> list[str]:
        model = form.get("model")
        if not isinstance(model, str) or model not in {m["path"] for m in self._model_catalog()}:
            model = self._own_model_folder(model)       # not in the list: a model folder of your own (an export, a download elsewhere)
        args = [kind, "--model", model] + (["--mlflow"] if kind == "eval" else [])
        if form.get("checkpoint") not in (None, "", "final", 0):
            raise LaunchError("a base model has no saved checkpoints: choose a model you trained to serve one of its steps")
        return args

    def _own_model_folder(self, value) -> str:
        """A Hugging Face model folder typed by the user: it must exist and hold config.json. It is passed as an argument, never run."""
        if not isinstance(value, str) or not value.strip():
            raise LaunchError("pick a model from the list, or give the folder of your own model")
        folder = self._path_arg(value, "model folder", folder=True)
        if not (Path(folder) / "config.json").is_file():
            raise LaunchError(f"{value} has no config.json: give a Hugging Face model folder (an exported model, or one you downloaded)")
        return folder

    def _serve_checkpoint_args(self, form: dict, run: Optional[str]) -> list[str]:
        """--checkpoint STEP when the form asks for a saved step of the run instead of the final model."""
        if form.get("checkpoint") in (None, "", "final", 0):
            return []
        try:
            step = int(form.get("checkpoint"))
        except (TypeError, ValueError):
            raise LaunchError("choose the final model or one of the saved checkpoints")
        if step not in self._steps(run):
            raise LaunchError(f"the run has no saved checkpoint at step {step}")
        return ["--checkpoint", str(step)]

    def _serve_engine_args(self, form: dict) -> list[str]:
        """--engine and the options that belong to it (nodes, copies, GPUs, conversation length, users)."""
        given = form.get("engine")
        engine = given or "ray"                                   # nothing chosen: the job's default, Ray Serve
        if engine not in ("ray", "vllm", "auto", "transformers"):
            raise LaunchError("the chat engine is ray, vllm, auto or transformers")
        if engine == "vllm":
            from . import serve_vllm
            if not serve_vllm.available(self._env):
                raise LaunchError(serve_vllm.install_hint())
        args = ["--engine", engine] if given else []
        if form.get("share"):
            from . import share
            if engine != "vllm":
                raise LaunchError("a model shared with API keys runs on vLLM: choose vLLM as the engine")
            try:
                args += ["--share", share.check_name(form["share"] if isinstance(form["share"], str) else "", "shared name")]
            except share.ShareError as e:
                raise LaunchError(str(e))
        if form.get("auto_restart") is True:
            args.append("--auto-restart")
        args += self._vllm_args(form, engine)
        nodes = _int(form.get("nodes"), "nodes", 1, 64, required=False)
        if nodes and nodes > 1:
            args += ["--nodes", str(nodes)]
        if form.get("spread") is True and engine == "vllm" and nodes and nodes > 1:
            args.append("--copies-over-nodes")              # copies on every node behind one address, not one copy split
        copies = _int(form.get("replicas"), "copies", 1, 256, required=False)
        if copies and engine == "transformers" and copies > 1:
            raise LaunchError("the Transformers engine runs one replica; choose Ray Serve for several replicas of the same model")
        if copies:
            args += ["--replicas", str(copies)]
        per_copy = _int(form.get("tensor_parallel"), "GPUs", 1, 64, required=False)
        gpus = None
        if engine != "auto":                                      # auto chooses the GPUs itself
            gpus = _int(form.get("gpus"), "GPUs per node", 1, self._profile_for(form).gpus_per_node or 64, required=False)
        if gpus:
            if copies:
                raise LaunchError("give the GPUs or the copies, not both")
            if per_copy and gpus % per_copy:
                raise LaunchError(f"{gpus} GPUs cannot be shared out as {per_copy} per copy")
            args += ["--gpus", str(gpus)]
        if per_copy and per_copy > 1:
            args += ["--tensor-parallel", str(per_copy)]
        dtype = form.get("dtype") or ""
        if dtype not in ("", "bfloat16", "float16", "float32"):
            raise LaunchError("precision is bfloat16, float16 or float32")
        if dtype and dtype != "bfloat16":
            args += ["--dtype", dtype]
        cap = _int(form.get("max_answer"), "longest answer", 16, 32768, required=False)
        if cap:
            args += ["--max-new-tokens-cap", str(cap)]
        if form.get("trust_remote_code") is True:
            args.append("--trust-remote-code")
        max_len = _int(form.get("context_len"), "max context length", 128, 4_000_000, required=False)
        if max_len and engine != "auto":
            args += ["--max-model-len", str(max_len)]
        if engine == "auto":
            context_len = _int(form.get("context_len"), "conversation length", 128, 4_000_000, required=False)
            if context_len:
                args += ["--context-len", str(context_len)]
            users = _int(form.get("users"), "users", 1, 100000, required=False)
            if users:
                args += ["--users", str(users)]
        return args

    def _vllm_args(self, form: dict, engine: str) -> list[str]:
        """The switches only vLLM has."""
        spec = form.get("speculative")
        if spec not in (None, False, True, "", "ngram", "mtp"):
            raise LaunchError("speculative decoding is ngram or mtp")
        args = ["--speculative"] + (["mtp"] if spec == "mtp" else []) if spec else []
        if form.get("cpu_cache") is True:
            args.append("--cpu-cache")
        if args and (_int(form.get("nodes"), "nodes", 1, 64, required=False) or 1) > 1:
            raise LaunchError("speculative decoding and the CPU cache work for a model on one node")
        if form.get("fp8") is True:
            if form.get("four_bit") is True:
                raise LaunchError("choose 8-bit or 4-bit weights, not both")
            args.append("--fp8")
        if form.get("mix_thinking") is True:
            args += ["--reasoning-parser", "none"]
        if args and engine != "vllm":
            raise LaunchError("these settings need vLLM: choose vLLM as the engine")
        return args

    def _eval_args(self, form: dict) -> list[str]:
        args = []
        if form.get("samples") is True:
            args.append("--save-samples")
        tasks = form.get("tasks") or ""
        if tasks:
            if not isinstance(tasks, str) or not TASKS.match(tasks):
                raise LaunchError("benchmark names are letters, digits, _ and - separated by commas")
            args += ["--tasks", tasks]
        limit = _int(form.get("limit"), "examples per task", 1, MAX_LIMIT, required=False)
        if limit:
            args += ["--limit", str(limit)]
        shots = _int(form.get("num_fewshot"), "examples shown in each question", 0, 50, required=False)
        if shots is not None:
            args += ["--num-fewshot", str(shots)]
        if form.get("skip_base") is True and not form.get("model"):     # a base model alone is the only thing to evaluate
            args.append("--skip-base")
        batch = form.get("batch_size")
        if batch not in (None, "", "auto"):
            args += ["--batch-size", str(_int(batch, "questions per batch", 1, 1024))]
        dtype = form.get("dtype") or ""
        if dtype not in ("", "bfloat16", "float16", "float32"):
            raise LaunchError("precision is bfloat16, float16 or float32")
        if dtype and dtype != "bfloat16":
            args += ["--dtype", dtype]
        from . import cluster_profile
        per_node = cluster_profile.current().gpus_per_node or 64
        gpus = _int(form.get("gpus"), "GPUs", 1, per_node, required=False)
        if gpus and gpus > 1:
            args += ["--gpus", str(gpus)]
        if form.get("tasks_dir"):
            args += ["--tasks-dir", self._path_arg(form.get("tasks_dir"), "folder of your own tests", folder=True)]
        nodes = _int(form.get("nodes"), "nodes", 1, MAX_NODES, required=False)
        if nodes and nodes > 1:
            from . import serve_vllm
            if not serve_vllm.available(self._env):
                raise LaunchError("a benchmark on several nodes runs the model with vLLM: " + serve_vllm.install_hint())
            if form.get("four_bit") is True:
                raise LaunchError("4-bit is for one node; on several nodes the model is split over them instead")
            from . import evaluate
            need = evaluate.api_ready()
            if need:
                raise LaunchError(need)
            args = [a for i, a in enumerate(args) if a != "--gpus" and (i == 0 or args[i - 1] != "--gpus")]
            args += ["--nodes", str(nodes)]
        return args


    def _path_arg(self, value, what: str, folder: bool = False) -> str:
        """An existing file (or folder) path typed by the user, refused when it is odd: the job runs it as an argument, never as code."""
        if not isinstance(value, str) or not value.strip() or len(value) > 1000 or any(c in value for c in "\n\r\0"):
            raise LaunchError(f"give the path of the {what}")
        p = Path(os.path.expanduser(value.strip()))
        if folder and not p.is_dir():
            raise LaunchError(f"{value} is not a folder")
        if not folder and not p.exists():
            raise LaunchError(f"{value} does not exist")
        return str(p.resolve())

    def _tool(self, form: dict, dry: bool) -> dict:
        tool = form.get("tool")
        if tool not in TOOLS:
            raise LaunchError("choose a tool: " + ", ".join(TOOLS))
        if tool == "recommend" and form.get("serve") is True:
            return self._serve_advice(form)
        if tool == "recommend":
            return self._tool_recommend(form)
        if tool == "export":
            args = self._export_args(form, dry)
        elif tool == "clean":
            args = self._clean_args(form)
        elif tool == "split":
            args = self._split_args(form)
        else:
            args = self._judge_args(form)
        extra = {"JUDGE_HOURS": str(_int(form.get("hours"), "hours", 1, MAX_HOURS, required=False) or 2)} if tool == "judge" else {}
        if not dry and self._bg and form.get("wait") is not True:
            self._guard(self._clock())
            return self._in_background(lambda: self._submit(args, False, extra))
        return self._submit(args, dry, extra)

    def _serve_advice(self, form: dict) -> dict:
        """The setup the Start inference form suggests for a run or a model folder (serve_pick.advise). Reads the model's config only."""
        from . import recommend, serve_pick
        from bhaskera import paths
        from .evaluate import EvalError, from_run
        adapter = None
        if form.get("run"):
            try:
                model, adapter = from_run(self._store or paths.mlflow_store(), self._run_id(form.get("run")))
            except EvalError as e:
                raise LaunchError(str(e))
        else:
            model = self._path_arg(form.get("model"), "model", folder=True)
        ctx = _int(form.get("context_len"), "max context length", 128, 4_000_000, required=False) or 4096
        try:
            data = serve_pick.advise(model, adapter, ctx, form.get("share") is True, self._profile_for(form))
        except (recommend.RecommendError, OSError, ValueError) as e:
            raise LaunchError(f"cannot suggest a setup for this model: {e}")
        return {"ok": True, "job": None, "dry": True, "data": data, "output": ""}

    def _tool_recommend(self, form: dict) -> dict:
        """Answered here, without a job: which method and how many GPUs suit this model."""
        model = form.get("model")
        if not isinstance(model, str) or not model.strip() or len(model) > 500 or any(c in model for c in "\n\r\0"):
            raise LaunchError("give a model folder or a model name such as Qwen3-14B")
        args = [sys.executable, "-m", "bhaskera.launcher.recommend", model.strip()]
        as_data = form.get("json") is True                       # the recipe form wants the answer as data, to fill in its choices
        if as_data:
            args.append("--json")
        gpu = form.get("gpu") or ""
        if gpu:
            if not isinstance(gpu, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", gpu):
                raise LaunchError("pick a GPU type from the list")
            args += ["--gpu", gpu]
        tokens = str(form.get("tokens") or "").replace(",", "").strip()
        if tokens:
            if not re.fullmatch(r"[1-9]\d{0,13}", tokens):
                raise LaunchError("the tokens of training data are a whole number")
            args += ["--tokens", tokens]
        try:
            done = self._run(args, cwd=str(self.kit), env=self._env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as e:
            raise LaunchError(f"could not run recommend: {e}")
        if as_data and done.returncode == 0:
            try:
                return {"ok": True, "job": None, "dry": True, "data": json.loads(done.stdout), "output": ""}
            except ValueError:
                pass
        return {"ok": done.returncode == 0, "job": None, "dry": True, "output": ((done.stdout or "") + (done.stderr or "")).strip()[-6000:]}

    def _export_args(self, form: dict, dry: bool = False) -> list[str]:
        """Merge a trained adapter into a full model, in exports/NAME. A folder of that name left by a merge that did not finish
        (export_info.json is written last) is renamed aside, not deleted, so the name can be used again."""
        run = self._run_id(form.get("run"))
        name = form.get("name") or f"merged-{run[:8]}"
        if not isinstance(name, str) or not SAFE_NAME.match(name):
            raise LaunchError("the folder name is letters, digits, _ . and -")
        out = self.kit / "exports" / name
        if out.exists():
            if (out / "export_info.json").exists() or not out.is_dir():
                raise LaunchError(f"{out} already exists: choose another name")
            busy = self._jobs_using(str(out))
            if busy:
                raise LaunchError(f"job {busy[0]} is still writing {out}: wait for it, or choose another name")
            if not dry:
                kept = out.with_name(f"{name}.unfinished-{time.strftime('%Y%m%d-%H%M%S', time.localtime(self._clock()))}")
                os.rename(out, kept)
        return ["tool", "export", "merge", "--run", run, "--out", str(out)]

    def _clean_args(self, form: dict) -> list[str]:
        """Clean a data file (remove duplicates and empty rows, optionally mask personal data)."""
        src = self._path_arg(form.get("input"), "data file or folder")
        if Path(src).is_dir() and (Path(src) / "submit.sh").is_file():
            raise LaunchError(f"{src} is a run folder (recipes, logs and every dataset in it), not one dataset: give the data folder inside it, "
                              f"for example {src}/data/<name>. A dataset registered on the run folder needs registering again on its own folder.")
        name = form.get("name") or (re.sub(r"[^A-Za-z0-9._-]+", "-", Path(src).name).strip("-.")[:50] or "data") + "-cleaned"
        if not isinstance(name, str) or not SAFE_NAME.match(name):
            raise LaunchError("the output name is letters, digits, _ . and -")
        fmt = form.get("format") or "chatml"
        if fmt not in DATA_FORMATS:
            raise LaunchError("the data format is one of " + ", ".join(DATA_FORMATS))
        out = self.kit / "data" / "clean" / (name if name.endswith(".jsonl") else name + ".jsonl")
        args = ["tool", "data_tools", "clean", src, str(out), "--format", fmt, "--register", out.stem[:64]]
        if form.get("mask_pii") is True:
            args.append("--mask-pii")
        return args

    def _split_args(self, form: dict) -> list[str]:
        """Split a data file or folder into training, validation and test files (a repeatable random split), registered as a dataset."""
        src = self._path_arg(form.get("input"), "data file or folder")
        if Path(src).is_dir() and (Path(src) / "submit.sh").is_file():
            raise LaunchError(f"{src} is a run folder, not one dataset: give the data folder inside it, for example {src}/data/<name>")
        name = form.get("name") or (re.sub(r"[^A-Za-z0-9._-]+", "-", Path(src).stem).strip("-.")[:50] or "data") + "-split"
        if not isinstance(name, str) or not SAFE_NAME.match(name) or len(name) > 64:
            raise LaunchError("the output name is letters, digits, _ . and - (at most 64)")
        shares = []
        for key, what, default in (("val", "validation", 2.0), ("test", "test", 2.0)):
            raw = form.get(key, default)
            try:
                x = float(raw)
            except (TypeError, ValueError):
                raise LaunchError(f"the {what} share is a number of percent")
            if not 0 <= x < 50 or (key == "val" and x <= 0):
                raise LaunchError(f"the {what} share is " + ("more than 0 and " if key == "val" else "") + "less than 50%")
            shares.append(x / 100)
        if sum(shares) >= 0.5:
            raise LaunchError("the validation and test shares together are less than 50%")
        seed = _int(form.get("seed"), "seed", 0, 2**31 - 1, required=False) or 0
        out = self.kit / "data" / "split" / name
        if out.exists():
            raise LaunchError(f"{out} already exists: choose another name")
        args = ["tool", "data_tools", "split", src, "--val-fraction", str(shares[0]), "--test-fraction", str(shares[1]), "--seed", str(seed),
                "--train-out", str(out / "train.jsonl"), "--val-out", str(out / "validation.jsonl"), "--register", name]
        if shares[1] > 0:
            args += ["--test-out", str(out / "test.jsonl")]
        return args

    def _judge_args(self, form: dict) -> list[str]:
        """Let a judge model (or the code tests) score the answers of a trained run."""
        run = self._run_id(form.get("run"))
        mode = form.get("mode") or "pairwise"
        if mode not in ("pairwise", "rubric", "code"):
            raise LaunchError("the judge mode is pairwise, rubric or code")
        args = ["judge", "--run", run, "--mode", mode]
        if mode != "code":
            args += ["--judge-model", self._path_arg(form.get("judge_model"), "judge model folder", folder=True)]
        if form.get("file"):
            args += ["--file", self._path_arg(form.get("file"), "questions file")]
        limit = _int(form.get("limit"), "questions", 1, 100000, required=False)
        if limit:
            args += ["--limit", str(limit)]
        return args

    def _submit(self, args: list, dry: bool, extra: Optional[dict] = None) -> dict:
        """Run submit.sh with these arguments (a dry run for Check first), with the same limits as every other start."""
        if not self._lock.acquire(blocking=False):
            raise LaunchError("another start is still running; wait for it to finish")
        try:
            now = self._clock()
            if not dry:
                self._guard(now)
                self._last = now
            env = {k: v for k, v in self._env.items() if k not in ("SKIP_QOS_CHECK", "SKIP_PREFLIGHT", "DRY_RUN")}
            env.update(extra or {})
            if dry:
                env["DRY_RUN"] = "1"
            try:
                done = self._run(["bash", str(self.kit / "submit.sh")] + args, cwd=str(self.kit), env=env, capture_output=True, text=True,
                                 timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                return {"ok": False, "job": None, "dry": dry, "output": f"submit.sh did not finish within {TIMEOUT_S} s; check squeue before trying again."}
            out = ((done.stdout or "") + (done.stderr or "")).strip()
            found = SUBMITTED.search(out)
            ok = done.returncode == 0 and (dry or bool(found))
            command = self.command_line(args, extra or {}, dry)
            if ok and not dry:
                self._starts.append(now)
                if found:
                    self._remember(found.group(1), args, extra or {}, command)
            return {"ok": ok, "job": found.group(1) if found else None, "dry": dry, "output": out[-6000:], "command": command}
        finally:
            self._lock.release()

    def _submit_fresh(self, args: list, extra: dict, save_dir: str) -> dict:
        """Restart of a training job: rename its checkpoint folder (nothing is deleted), then submit, so the run starts at step 0."""
        kept = f"{save_dir.rstrip('/')}.before-restart-{time.strftime('%Y%m%d-%H%M%S', time.localtime(self._clock()))}"
        try:
            os.rename(save_dir, kept)
        except OSError as e:
            raise LaunchError(f"could not move the old checkpoints aside ({e}), so the job would continue from them instead of "
                              "starting over: move or rename the folder yourself, then restart") from e
        out = self._submit(args, False, extra)
        out["output"] = (out.get("output") or "") + f"\nThe old checkpoints are kept in {kept}"
        return out

    def _eval_data_ready(self, args: list, extra: dict) -> Optional[dict]:
        """Compute nodes have no internet, so a benchmark whose test data is not in the cache fails at once. Check it here (offline) and
        download what is missing on this node first. None when all is there; otherwise the answer for the page, and nothing is submitted."""
        from . import evaluate
        val = lambda flag: args[args.index(flag) + 1] if flag in args[:-1] else ""      # noqa: E731
        tasks = val("--tasks") or evaluate.DEFAULT_TASKS
        folder = val("--tasks-dir") or extra.get("BHASKERA_TASKS_DIR", "")
        cmd = [sys.executable, "-m", "bhaskera.launcher.evaluate", "cached", "--tasks", tasks] + (["--tasks-dir", folder] if folder else [])
        env = {**self._env, **extra}
        try:
            done = self._run(cmd, cwd=str(self.kit), env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return None                                   # could not tell: submit, the job says what is wrong
        if done.returncode == 0:
            return None
        out = ((done.stdout or "") + (done.stderr or "")).strip()
        missing = []
        for line in reversed(out.splitlines()):
            try:
                missing = json.loads(line).get("missing") or []
                break
            except (ValueError, AttributeError):
                continue
        if done.returncode != 3 or not missing:
            return {"ok": False, "job": None, "dry": False, "output": out[-1500:] or "the benchmark could not be checked"}
        names = ",".join(missing)
        online = {k: v for k, v in env.items() if k not in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")}
        get = [sys.executable, "-m", "bhaskera.launcher.evaluate", "prepare", "--tasks", names] + (["--tasks-dir", folder] if folder else [])
        try:
            got = self._run(get, cwd=str(self.kit), env=online, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
            ok, tail = got.returncode == 0, ((got.stdout or "") + (got.stderr or "")).strip()[-800:]
        except (OSError, subprocess.SubprocessError) as e:
            ok, tail = False, str(e)
        if ok:
            return None
        return {"ok": False, "job": None, "dry": False,
                "output": f"The test data for {names} is not on the cluster yet, and this node could not download it (it may have no internet).\n"
                          f"Download it once on a login node with internet, then start again:\n"
                          f"  python -m bhaskera.launcher.evaluate prepare --tasks {names}\n\n{tail}"}

    def _in_background(self, work: Callable[[], dict]) -> dict:
        """Run ``work`` (it calls submit.sh) in a thread and answer at once: the page asks for the result with the token, so the dialog closes
        right away instead of waiting for the login node's checks."""
        import secrets
        token = secrets.token_hex(8)
        self._pending[token] = None

        def run() -> None:
            try:
                result = work()
            except LaunchError as e:
                result = {"ok": False, "job": None, "dry": False, "output": str(e)}
            except Exception as e:                       # never leave the page waiting forever
                result = {"ok": False, "job": None, "dry": False, "output": f"the start failed: {e}"}
            self._pending[token] = result
            if self.after_change:
                try:
                    self.after_change()
                except Exception:
                    pass
        threading.Thread(target=run, daemon=True, name=f"start-{token}").start()
        return {"ok": True, "pending": token, "job": None, "dry": False, "output": "submitting"}

    def pending(self, token: str) -> dict:
        """The result of a start that was answered with a token: {'done': False} until submit.sh has finished."""
        if not isinstance(token, str) or token not in self._pending:
            return {"done": True, "ok": False, "output": "this start is not known (the page may have been reloaded)"}
        result = self._pending[token]
        if result is None:
            return {"done": False}
        if len(self._pending) > 200:                     # keep the table small
            for k in [k for k, v in self._pending.items() if v is not None][:100]:
                self._pending.pop(k, None)
        return {"done": True, **result}

    def _guard(self, now: float) -> None:
        self._starts = [t for t in self._starts if now - t < 3600]
        if now - self._last < MIN_GAP_S:
            raise LaunchError("one moment: the last start was only just now")
        if len(self._starts) >= STARTS_PER_HOUR:
            raise LaunchError(f"{STARTS_PER_HOUR} jobs were started from this page in the last hour; use the terminal for more")

    def launch(self, form: dict) -> dict:
        if form.get("tool") == "recommend":         # an answer only: nothing changes
            return self._launch_form(form)
        try:
            return self._launch_form(form)
        finally:
            self.forget_options()                   # a start, a new test or a cancel changes what the form lists

    def _launch_form(self, form: dict) -> dict:
        """{'ok', 'job', 'output'} for action 'start' (a job is submitted) or 'check' (limits and preflight only)."""
        kind = form.get("kind")
        files_only = {"dataset": self._data, "download": self._download, "hf": self._hf, "runs": self._remove_runs, "modeldir": self._model_dir_edit, "regmodel": self._model_version_edit, "jobs": self._hide_jobs, "upload": self._upload}
        if isinstance(kind, str) and kind in files_only:        # these need no Slurm account: they work on files and on Hugging Face
            return files_only[kind](form)
        reason = self.disabled_reason()
        if reason:
            raise LaunchError(reason)
        dry = form.get("action") == "check"
        own_handlers = {"register": self._register, "cancel": self._cancel, "recipe": self._recipe, "tokenize": self._tokenize,
                        "evaltask": self._evaltask, "sweep": self._sweep, "tool": self._tool}
        if isinstance(kind, str) and kind in own_handlers:
            return own_handlers[kind](form, dry)
        args, extra = self.build(form)
        aside = extra.pop(SET_ASIDE, None)
        try:
            diskguard.floor(self.kit)                                  # logs and results need a little room, whatever the job is
        except diskguard.DiskError as e:
            raise LaunchError(str(e))
        if not dry and args and args[0] == "eval":
            work = lambda: self._eval_data_ready(args, extra) or self._submit(args, False, extra)     # noqa: E731
        elif aside and not dry:
            work = lambda: self._submit_fresh(args, extra, aside)                                   # noqa: E731
        else:
            work = lambda: self._submit(args, dry, extra)                                           # noqa: E731
        if not dry and self._bg and form.get("wait") is not True:
            self._guard(self._clock())                                  # the limits are checked now, so a refusal shows in the dialog
            return self._in_background(work)
        return work()
