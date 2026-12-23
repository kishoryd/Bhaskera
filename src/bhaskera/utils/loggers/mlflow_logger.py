"""
bhaskera.utils.loggers.mlflow_logger
====================================
Push-based experiment-tracking logger using MLflow.

Why this exists
---------------
On a SLURM cluster, the GPU node is not directly reachable. A pull-based
Prometheus + Grafana stack forces the user to:
    * open a port on every compute node,
    * generate a fresh scrape config every job,
    * SSH-tunnel into a Grafana that lives on a particular login node,
    * remember which login node that was last time.

This logger inverts the flow: the *training process* writes its metrics
to an MLflow tracking store (default: a file-backed store under
``$HOME/mlflow-runs``). Because login nodes share ``$HOME`` with compute
nodes on most clusters, the UI process on the login node reads the same
directory the trainer writes to — no server, no auth, no port collisions.

Run identity
------------
A run is uniquely identified by:
    * ``run_id``        — MLflow's opaque ID (assigned on ``start_run``).
    * ``run_name``      — the human-friendly name from ``cfg.logging.run_name``.
    * ``slurm_job``     — ``$SLURM_JOB_ID`` if present (so multi-rank runs
                          from the same sbatch share an alias for sorting).
    * ``framework``     — always ``"bhaskera"``.
    * ``tracker``       — always ``"mlflow"`` (so multi-backend runs can
                          be told apart in a fan-out setup).
    * ``project`` / ``experiment`` — ``cfg.logging.project`` (overridable
                                     via ``cfg.logging.mlflow_experiment``).

Rank fan-in
-----------
By default only rank 0 publishes; per-GPU metrics from ``system_stats()``
already include the gpu index in the key, so a single run is enough for
the common case. To explicitly log per-rank breakdowns set
``cfg.logging.mlflow_log_all_ranks: true``; each rank then opens its own
MLflow run and prefixes every metric with ``node_<hostname>_`` so an
N-node × M-GPU job shows N×M independent curves in the comparison view.

Graceful degradation
--------------------
If ``mlflow`` is not installed or the store URI is unreachable, this
logger becomes a no-op and prints a single warning. The training loop
is never blocked by metrics. A bounded queue plus a daemon worker
thread absorb transient slowness; a slow/jittery store cannot stall
the train step.
"""
from __future__ import annotations

from bhaskera import paths

import logging
import os
import queue
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .base import BaseLogger
from .mlflow_metrics import is_system, normalize_level, wanted

logger = logging.getLogger(__name__)

# How many backlogged metric batches we keep before dropping (oldest first).
# At 10 Hz logging and ~50 metrics/step, 2048 is ~3 minutes of buffer.
_QUEUE_MAXSIZE = 2048

# MLflow's hard limit on a single param value.
_PARAM_VALUE_MAX = 500


class MLflowLogger(BaseLogger):
    """
    Write metrics to an MLflow tracking store.

    Construct only on ranks that should publish (default: rank 0). Pass
    ``rank`` / ``world_size`` so the run is tagged correctly. The
    constructor is fast — all I/O happens on a background thread.

    Required from ``cfg.logging``:
        ``project``     : experiment / project name.
        ``run_name``    : run name shown in the UI.
    Optional:
        ``mlflow_tracking_uri``       (str, default ``file://$HOME/mlflow-runs``;
                                       env override ``MLFLOW_TRACKING_URI``)
        ``mlflow_experiment``         (str, default = ``project``)
        ``mlflow_log_all_ranks``      (bool, default False)
        ``mlflow_log_artifacts_every``(int, default 50) — training.log
                                       artifact push cadence (steps).
        ``mlflow_metrics``            (str, default ``essential``) — which curves are
                                       written; see utils/loggers/mlflow_metrics.py.
        ``tags``                      (list[str]) — k:v or bare strings.
        ``group``                     (str) — sweep / cohort label.
    """

    def __init__(self, cfg, *, rank: int = 0, world_size: int = 1) -> None:
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._hostname = socket.gethostname()
        self._available = False
        self._run_id: Optional[str] = None
        self._mlflow = None
        self._queue: "queue.Queue[tuple[dict, int]]" = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._dropped = 0

        log_cfg = cfg.logging
        self._metrics_level = normalize_level(getattr(log_cfg, "mlflow_metrics", "essential"))
        self._tracing = bool(getattr(log_cfg, "mlflow_tracing", False))
        self._eval_report = bool(getattr(log_cfg, "mlflow_eval_report", True))
        self._eval_history: list[dict] = []
        log_all = bool(getattr(log_cfg, "mlflow_log_all_ranks", False))
        if rank != 0 and not log_all:
            # Silent participant. Keep the no-op shape so MultiLogger
            # doesn't have to special-case None.
            logger.debug(
                f"MLflowLogger: rank {rank} is silent (mlflow_log_all_ranks=false)"
            )
            return

        # MLflow 3.15 refuses the file store unless this is set. The module and train.sbatch set it; a plain
        # bhaskera-train (no Slurm, no module) would otherwise lose all logging.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        try:
            import mlflow  # type: ignore
        except Exception as e:
            logger.warning(
                f"MLflowLogger: 'mlflow' not importable ({e}) — logger is a no-op. "
                "Install with: pip install mlflow"
            )
            return

        uri, experiment, run_name = self._read_settings(log_cfg)
        if not self._start_run(mlflow, uri, experiment, run_name):
            return
        self._mlflow = mlflow

        # Tag and parametrise the run. All non-fatal.
        try:
            self._log_run_identity(cfg)
        except Exception as e:
            logger.debug(f"MLflowLogger: identity logging failed: {e}")

        self._open_training_log()

        self._available = True
        self._worker = threading.Thread(
            target=self._pump,
            name="bhaskera-mlflow-logger",
            daemon=True,
        )
        self._worker.start()

        logger.info(
            f"MLflowLogger ready (uri={uri}, experiment={experiment}, "
            f"run_id={self._run_id}, run_name={run_name})"
        )
        if self._log_file is not None:
            logger.info(f"MLflowLogger: training.log → {self._log_file}")

    def _read_settings(self, log_cfg) -> tuple[str, str, str]:
        """The tracking uri, experiment and run name; also sets how often artifacts and GPU stats are pushed."""
        uri = getattr(log_cfg, "mlflow_tracking_uri", None) or paths.mlflow_uri()   # config first, then the environment, then the default
        experiment = getattr(log_cfg, "mlflow_experiment", None) or getattr(log_cfg, "project", "bhaskera")
        run_name = getattr(log_cfg, "run_name", "run")
        self._artifacts_every = max(1, int(getattr(log_cfg, "mlflow_log_artifacts_every", 50) or 50))
        self._gpu_every_n = max(1, int(getattr(log_cfg, "log_gpu_every_n_steps", 10) or 10))   # same periodic GPU snapshot as WandbLogger
        return uri, experiment, run_name

    def _start_run(self, mlflow, uri: str, experiment: str, run_name: str) -> bool:
        """Open the MLflow run. False (the logger stays a no-op) if the store cannot be made or the run cannot start."""
        if uri.startswith("file://"):
            try:
                Path(uri[len("file://"):]).mkdir(parents=True, exist_ok=True)
            except OSError as e:
                logger.warning(f"MLflowLogger: could not create store dir {uri!r}: {e} — no-op.")
                return False
        try:
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            run = mlflow.start_run(run_name=run_name)
            self._run_id = run.info.run_id
            # The run id is what serve, eval, register and resume take: print it so a terminal user finds it in the job log.
            print(f"=== MLflow run id: {self._run_id} (run name: {run_name}) ===", flush=True)
        except Exception as e:
            logger.warning(f"MLflowLogger: start_run failed at {uri!r}: {e} — logger is a no-op.")
            return False
        return True

    def _open_training_log(self) -> None:
        """Make the run's local folder and an empty training.log in it, one that can be followed with tail -f."""
        self._artifact_dir = paths.state_dir() / "runs" / self._run_id
        try:
            self._artifact_dir.mkdir(parents=True, exist_ok=True)
            self._log_file = self._artifact_dir / "training.log"
            self._log_file.write_text("")
        except OSError as e:
            logger.warning(f"MLflowLogger: cannot create local artifact dir: {e}")
            self._log_file = None

    # Identity / params / tags
    def _log_run_identity(self, cfg) -> None:
        log_cfg = cfg.logging
        # The fluent mlflow.set_tag / log_param take no run_id in MLflow 3, so tags and params go through the
        # client; without this, runs carried no tags (such as slurm_job) and no params.
        mlflow = self._mlflow.tracking.MlflowClient()
        run_id = self._run_id

        # Tags: framework / tracker first, then host / SLURM, then user tags.
        tags: dict[str, str] = {
            "framework": "bhaskera",
            "tracker": "mlflow",
            "host": self._hostname,
            "rank": str(self._rank),
            "world_size": str(self._world_size),
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
            "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST", ""),
        }
        try:                                                     # the version of the data this run trains on, when it was registered
            from bhaskera import dataversions
            tags.update(dataversions.run_tags(cfg))
        except Exception:
            pass
        ckpt = getattr(cfg, "checkpoint", None)
        if getattr(ckpt, "enabled", False) and getattr(ckpt, "save_dir", None):      # the full path: a recipe's may be relative
            tags["checkpoint_dir"] = os.path.abspath(ckpt.save_dir)
        resumed = os.environ.get("BHASKERA_RESUME_OF")          # set by `submit.sh resume`: the run this one continues
        if resumed:
            tags["resumed_from"] = resumed
        group = getattr(log_cfg, "group", None)
        if group:
            tags["group"] = str(group)
        for t in (getattr(log_cfg, "tags", None) or []):
            if not isinstance(t, str):
                continue
            if ":" in t:
                k, v = t.split(":", 1)
                tags[k.strip()] = v.strip()
            else:
                tags[t.strip()] = "true"
        for k, v in tags.items():
            try:
                mlflow.set_tag(run_id, k, _truncate(v, _PARAM_VALUE_MAX))
            except Exception:
                pass

        # Params: high-level run identity + full nested cfg.as_dict().
        base_params = {
            "host": self._hostname,
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
            "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST", ""),
            "world_size": self._world_size,
            "rank": self._rank,
            "num_gpus": _num_gpus(),
        }
        for k, v in base_params.items():
            try:
                mlflow.log_param(run_id, k, _truncate(str(v), _PARAM_VALUE_MAX))
            except Exception:
                pass

        # Nested cfg: flatten with dot notation; any value over 500 chars is
        # split further (or json-dumped + truncated, with a note).
        try:
            cfg_dict = cfg.as_dict()
        except Exception:
            cfg_dict = {}
        for k, v in _flatten(cfg_dict):
            try:
                mlflow.log_param(run_id, k, _truncate(_stringify(v), _PARAM_VALUE_MAX))
            except Exception:
                # MLflow rejects duplicate / oversized params silently here.
                pass

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if not self._available or not metrics:
            return
        if "eval/loss" in metrics:                      # kept for the evaluation report written at the end
            self._eval_history.append({"step": int(step), "eval_loss": metrics["eval/loss"],
                                       "eval_accuracy": metrics.get("eval/accuracy"),
                                       "eval_perplexity": metrics.get("eval/perplexity")})
        # periodic GPU snapshot, every log_gpu_every_n_steps
        if self._metrics_level == "full" and int(step) % self._gpu_every_n == 0:
            from bhaskera.utils.system_stats import system_stats, cuda_memory_stats
            metrics = {**metrics, **system_stats(), **cuda_memory_stats()}
        # Local append happens synchronously — it's cheap (one file write)
        # and gives tail -f users instant feedback.
        if self._log_file is not None:
            try:
                line = _format_training_log_line(metrics, int(step))
                with open(self._log_file, "a") as f:
                    f.write(line + "\n")
            except OSError as e:
                logger.debug(f"MLflowLogger: training.log append failed: {e}")

        # MLflow round-trips happen on the worker thread.
        try:
            self._queue.put_nowait((dict(metrics), int(step)))
        except queue.Full:
            self._dropped += 1
            # Drain one to make room — newest data is most useful.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((dict(metrics), int(step)))
            except queue.Full:
                pass
            if self._dropped % 100 == 1:
                logger.warning(
                    f"MLflowLogger: dropped {self._dropped} metric batches "
                    "(store slow or unreachable)"
                )

    def finish(self, failed: bool = False) -> None:
        """Close the run. A failed run is marked FAILED, so its curves stay in MLflow and show how far it got."""
        if not self._available:
            return
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=10.0)
            if self._worker.is_alive():
                logger.warning("MLflowLogger: worker did not exit in 10s — closing anyway")

        # Final artifact push so the last steps' lines are visible in the UI.
        self._upload_log_artifact()
        self._write_eval_report()
        if getattr(self, "_tracing", False):             # traces are written in the background: wait for them
            try:
                self._mlflow.flush_trace_async_logging()
            except Exception as e:
                logger.debug(f"MLflowLogger: flushing traces failed: {e}")

        try:
            if self._mlflow is not None and self._run_id is not None:
                self._mlflow.end_run(status="FAILED" if failed else "FINISHED")
        except Exception as e:
            logger.debug(f"MLflowLogger: end_run failed: {e}")

    def span(self, name, **attributes):
        """One phase of training as a trace in the run (only with ``mlflow_tracing``); otherwise it does nothing.
        Tracing never raises into training."""
        return _span(self, name, attributes)

    def _client(self):
        uri = self._mlflow.get_tracking_uri()
        return self._mlflow.tracking.MlflowClient(tracking_uri=uri, registry_uri=uri)

    def _write_eval_report(self) -> None:
        """The evaluation history as a table and a short summary, stored with the run (``evaluation/``)."""
        history = getattr(self, "_eval_history", [])
        if not (self._available and self._run_id and history and getattr(self, "_eval_report", True)):
            return
        try:
            client = self._client()
            columns = {k: [row.get(k) for row in history] for k in ("step", "eval_loss", "eval_accuracy", "eval_perplexity")}
            columns = {k: v for k, v in columns.items() if k == "step" or any(x is not None for x in v)}
            client.log_table(self._run_id, data=columns, artifact_file="evaluation/history.json")
            best = min(history, key=lambda r: r["eval_loss"])
            client.log_dict(self._run_id, {"evaluations": len(history), "final": history[-1], "best": best},
                            "evaluation/summary.json")
        except Exception as e:
            logger.debug(f"MLflowLogger: evaluation report failed: {e}")

    def log_eval_samples(self, rows, step):
        """A table of evaluation examples (prompt, reference, prediction, match) for one evaluation."""
        if not (self._available and self._run_id and rows):
            return
        try:
            columns = {k: [r[k] for r in rows] for k in ("prompt", "reference", "prediction", "match")}
            self._client().log_table(self._run_id, data=columns, artifact_file=f"evaluation/samples_step{int(step)}.json")
        except Exception as e:
            logger.debug(f"MLflowLogger: evaluation samples failed: {e}")

    def log_adapter(self, path, register_as=None, tags=None):
        """Store the exported adapter folder with the run (artifact path ``adapter``) and, when ``register_as`` is
        given, register it as a new version of that model in the MLflow model registry. Returns the version."""
        if not self._available or self._run_id is None:
            return None
        uri = self._mlflow.get_tracking_uri()      # the registry lives in the same store as the runs
        client = self._mlflow.tracking.MlflowClient(tracking_uri=uri, registry_uri=uri)
        try:
            client.log_artifacts(self._run_id, str(path), artifact_path="adapter")
        except Exception as e:
            logger.warning(f"MLflowLogger: could not store the adapter with the run: {e}")
            return None
        if not register_as:
            return None
        return self._register(client, register_as, f"{client.get_run(self._run_id).info.artifact_uri}/adapter", "peft-lora", tags)

    def log_full_model(self, checkpoint, register_as, tags=None):
        """Register the last checkpoint of a run that trained every weight. Returns the version, or None."""
        if not self._available or self._run_id is None:
            return None
        if not os.path.exists(os.path.join(str(checkpoint), ".complete")):
            logger.warning(f"MLflowLogger: {register_as} is not registered: there is no complete checkpoint at {checkpoint}")
            return None
        uri = self._mlflow.get_tracking_uri()
        client = self._mlflow.tracking.MlflowClient(tracking_uri=uri, registry_uri=uri)
        return self._register(client, register_as, os.path.abspath(str(checkpoint)), "full-model", tags)

    def _register(self, client, register_as, source, kind, tags):
        try:
            try:
                client.create_registered_model(register_as, description="Models trained with ExaAI (built on Bhaskera)")
            except Exception:
                pass                                   # it exists already: this run adds a version
            version = client.create_model_version(
                register_as, source=source, run_id=self._run_id,
                tags={"framework": "bhaskera", "format": kind, **{str(k): str(v) for k, v in (tags or {}).items()}})
            logger.info(f"MLflowLogger: registered {register_as} version {version.version}")
            return str(version.version)
        except Exception as e:
            logger.warning(f"MLflowLogger: could not register the model as {register_as!r}: {e}")
            return None

    def _pump(self) -> None:
        """
        Background pump.

        Pulls (metrics, step) batches off the queue and writes them to
        MLflow. Survives transient store errors via exponential backoff
        capped at 30s; the queue absorbs the gap. Tracks the last step
        seen and uploads the local training.log as a run artifact every
        ``mlflow_log_artifacts_every`` steps.
        """
        backoff = 0.5
        last_uploaded_step = -1
        while not (self._stop.is_set() and self._queue.empty()):
            try:
                metrics, step = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._flush_one(metrics, step)
                backoff = 0.5
            except Exception as e:
                logger.debug(f"MLflowLogger: log_metrics failed (step={step}): {e}")
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)
                continue

            # Periodic artifact upload (cheap on a file store: it's a copy).
            if (
                self._log_file is not None
                and step // self._artifacts_every
                != last_uploaded_step // self._artifacts_every
            ):
                self._upload_log_artifact()
                last_uploaded_step = step

    def _flush_one(self, metrics: dict[str, Any], step: int) -> None:
        safe: dict[str, float] = {}
        for raw_key, raw_val in metrics.items():
            try:
                fv = float(raw_val)
            except (TypeError, ValueError):
                continue
            key = self._translate_key(raw_key)
            if wanted(key, self._metrics_level):
                safe["system/" + key if is_system(str(raw_key).replace("/", "_")) else key] = fv
        if not safe:
            return
        self._mlflow.log_metrics(safe, step=step, run_id=self._run_id)

    def _translate_key(self, raw: str) -> str:
        """``gpu/0/util_pct`` → ``gpu_0_util_pct``; prefix node_ if requested."""
        # Slashes in MLflow keys are deprecated.
        key = raw.replace("/", "_")
        if self._rank != 0 or _should_prefix_node(self):
            key = f"node_{_sanitize_host(self._hostname)}_{key}"
        return key

    def _upload_log_artifact(self) -> None:
        if self._log_file is None or not self._available:
            return
        try:
            if self._log_file.exists() and self._log_file.stat().st_size > 0:
                self._mlflow.log_artifact(str(self._log_file), run_id=self._run_id)
        except Exception as e:
            logger.debug(f"MLflowLogger: log_artifact failed: {e}")


def _should_prefix_node(self_obj: MLflowLogger) -> bool:
    """Prefix metric names with the node hostname when log_all_ranks is set
    (so an N-node × M-GPU job produces N×M independent curves)."""
    return getattr(self_obj, "_prefix_node", False)


def _sanitize_host(h: str) -> str:
    """Make a hostname safe for use as an MLflow metric-name prefix."""
    return "".join(c if (c.isalnum() or c in "_-.") else "_" for c in h)


def _truncate(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _stringify(v: Any) -> str:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return str(v)
    try:
        import json
        return json.dumps(v, default=str, sort_keys=True)
    except Exception:
        return repr(v)


def _flatten(d: Any, prefix: str = "") -> "list[tuple[str, Any]]":
    """Flatten a nested dict to dotted keys: ``training.distributed.fsdp.cpu_offload``."""
    out: list[tuple[str, Any]] = []
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten(v, key))
    elif isinstance(d, (list, tuple)):
        # Don't enumerate large lists as individual params — keep the list
        # as a single (truncated) JSON value.
        out.append((prefix, list(d)))
    else:
        out.append((prefix, d))
    return out


def _num_gpus() -> int:
    """Best-effort GPU count. Tries CUDA_VISIBLE_DEVICES, torch, then 0."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return len([x for x in cvd.split(",") if x.strip()])
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except Exception:
        pass
    return 0


# Live training-log line renderer

_THROUGHPUT_KEYS = ("tokens/s", "tokens_per_sec", "throughput", "samples/s", "samples_per_sec")
_RENDERED_FORCED = {"loss", "lr", *_THROUGHPUT_KEYS}
_MODEL_KEYS = ("model/total_params", "model/trainable_params", "model/world_size")

def _as_float(value) -> Optional[float]:
    """The value as a float, or None when it is not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value) -> Optional[int]:
    """The value as a whole number (rounded toward zero), or None when it is not a number."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _model_parts(metrics: dict) -> tuple[list[str], set]:
    """"total_params=7.0e+09" for every model/... metric. Also returns the keys that were used."""
    parts, used = [], set()
    for key in sorted(metrics):
        if key.startswith("model/") and _as_float(metrics[key]) is not None:
            parts.append(f"{key.split('/', 1)[1]}={_fmt_number(_as_float(metrics[key]))}")
            used.add(key)
    return parts, used


def _one_gpu_parts(i: int, sub: dict) -> tuple[list[str], set]:
    """Utilization, memory, temperature and power of GPU number i, as short "name=value" parts.
    `sub` holds the metrics of that GPU, keyed without the "gpu/<i>/" start. Also returns the full keys that were used."""
    prefix = f"gpu/{i}/"
    parts, used = [], set()

    def number(name, as_whole=False):
        if name not in sub:
            return None
        return _as_int(sub[name]) if as_whole else _as_float(sub[name])

    util = number("util_pct", as_whole=True)
    if util is not None:
        parts.append(f"gpu{i}_util={util}%")
        used.add(prefix + "util_pct")
    used_mib = number("mem_used_mib") if sub.get("mem_used_mib") is not None else None
    if used_mib is not None:
        total_mib = sub.get("mem_total_mib")
        if total_mib is not None:
            total_gb = _as_float(total_mib)
            if total_gb is not None:
                parts.append(f"gpu{i}_mem={used_mib / 1024.0:.1f}G/{total_gb / 1024.0:.1f}G")
                used.update({prefix + "mem_total_mib", prefix + "mem_used_mib"})
        else:
            parts.append(f"gpu{i}_mem={used_mib / 1024.0:.1f}G")
            used.add(prefix + "mem_used_mib")
    temp = number("temp_c", as_whole=True)
    if temp is not None:
        parts.append(f"gpu{i}_temp={temp}C")
        used.add(prefix + "temp_c")
    power = number("power_w", as_whole=True)
    if power is not None:
        parts.append(f"gpu{i}_power={power}W")
        used.add(prefix + "power_w")
    return parts, used


def _gpu_parts(metrics: dict) -> tuple[list[str], set]:
    """The parts for every GPU that has metrics named "gpu/<index>/<what>". Also returns the keys that were used."""
    indexes = set()
    for key in metrics:
        pieces = key.split("/")
        if key.startswith("gpu/") and len(pieces) >= 3 and pieces[1].isdigit():
            indexes.add(int(pieces[1]))
    parts, used = [], set()
    for i in sorted(indexes):
        prefix = f"gpu/{i}/"
        sub = {k[len(prefix):]: v for k, v in metrics.items() if k.startswith(prefix)}
        gpu_parts, gpu_used = _one_gpu_parts(i, sub)
        parts += gpu_parts
        used |= gpu_used
    return parts, used


def _format_training_log_line(metrics: dict, step: int) -> str:
    """One line of the live training log: "[time] step=N | loss=... | lr=... | tokens_per_sec=... | model | gpus | the rest"."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts: list[str] = [f"step={step}"]

    loss = _as_float(metrics["loss"]) if "loss" in metrics else None
    if loss is not None:
        parts.append(f"loss={loss:.4f}")
    lr = _as_float(metrics["lr"]) if "lr" in metrics else None
    if lr is not None:
        parts.append(f"lr={lr:.2e}")
    for key in _THROUGHPUT_KEYS:                # only the first of these that is present
        if key in metrics:
            speed = _as_int(metrics[key])
            if speed is not None:
                parts.append(f"{key.replace('/', '_')}={speed}")
            break

    model_parts, model_used = _model_parts(metrics)
    gpu_parts, gpu_used = _gpu_parts(metrics)
    parts += model_parts + gpu_parts

    for key in sorted(metrics):                 # everything else that is a number, in alphabetical order
        if key in _RENDERED_FORCED or key in gpu_used or key in model_used:
            continue
        value = _as_float(metrics[key])
        if value is not None:
            parts.append(f"{key}={_fmt_number(value)}")
    return f"[{timestamp}] " + " | ".join(parts)


def _fmt_number(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e6:
        return f"{x:.2e}"
    if abs(x) >= 100:
        return f"{x:.1f}"
    return f"{x:.4f}".rstrip("0").rstrip(".")


class _NullSpan:
    def set_outputs(self, *_a, **_k):
        pass

    def set_attribute(self, *_a, **_k):
        pass

    def set_attributes(self, *_a, **_k):
        pass


def _span(lg, name, attributes):
    import contextlib

    @contextlib.contextmanager
    def manager():
        cm = sp = None
        if lg._available and getattr(lg, "_tracing", False):
            try:
                cm = lg._mlflow.start_span(name=name, attributes=attributes)
                sp = cm.__enter__()
            except Exception as e:
                logger.debug(f"MLflowLogger: span {name!r} not started: {e}")
                cm = None
        try:
            yield sp if cm is not None else _NullSpan()
        except BaseException as e:
            if cm is not None:
                try:
                    cm.__exit__(type(e), e, e.__traceback__)
                except Exception:
                    pass
            raise
        else:
            if cm is not None:
                try:
                    cm.__exit__(None, None, None)
                except Exception as e:
                    logger.debug(f"MLflowLogger: span {name!r} not closed: {e}")

    return manager()
