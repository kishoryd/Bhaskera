
# Command Reference

ExaAI is used from the terminal first; the [dashboard](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/homepage/) runs the same commands. Load it with `module load bhaskera/1.0.0`
(or `source <install>/bhaskera-activate.sh`) and work in your run folder (`~/bhaskera-runs`, a copy of the kit with `submit.sh`).
This page lists every option ExaAI has: each command with every flag (the command's own `--help`, collected from the installed version), every `submit.sh` mode, every [recipe setting](#recipe-settings) and every [environment variable](#environment-variables).

## Common tasks

| To do this | Run |
|---|---|
| Get advice for a model | `./submit.sh recommend <model folder> --tokens 50000000 --hours 6` |
| Prepare (tokenise) data | `./submit.sh tokenize configs/text/tokenize.yaml` |
| Check a recipe without queuing | `DRY_RUN=1 ./submit.sh recipes/my-run.yaml 4` |
| Train | `./submit.sh recipes/my-run.yaml <nodes> [hours]` |
| Continue a stopped run | `./submit.sh resume --run <run id>` |
| Save a trained model under a name | `python -m bhaskera.launcher.register add --run <run id> --name my-model --alias champion` |
| Chat with it | `./submit.sh serve --run my-model@champion [--engine vllm]` |
| Let others use it | `./submit.sh serve ... --share <name>` and `bhaskera-gateway`: see [Sharing a model](sharing.md) |
| Benchmark it (text) | `./submit.sh eval --run <run id> --tasks arc_easy,hellaswag` |
| Benchmark it (pictures, video, audio) | `python -m bhaskera.launcher.evaluate media --run <run id> --data val.jsonl` |
| Merged Hugging Face folder | `./submit.sh tool export merge --run <run id> --out exports/my-model` |
| Clean a data file | `./submit.sh tool data_tools clean in.jsonl out.jsonl --mask-pii` |
| The page, MLflow and the laptop tunnel | `bhaskera-dashboard ray` |

## submit.sh

`submit.sh` (in your run folder) puts every job on the right partition with the right time limit, from the cluster profile.

| Mode | Command | What it does |
|---|---|---|
| train | `./submit.sh <recipe.yaml> <nodes> [hours]` | runs `bhaskera-preflight`, then the training job |
| tokenize | `./submit.sh tokenize <tokenize.yaml>` | prepare data (1 node) |
| resume | `./submit.sh resume --run <id> [--step N] [--nodes N] [--hours H]` | continue a stopped run from its last or an earlier checkpoint |
| serve | `./submit.sh serve --run <id> [--engine ray\|vllm\|auto] [--nodes N]` | chat server for a trained model |
| eval | `./submit.sh eval --run <id> --tasks <list> [--limit N]` | benchmark the tuned model next to its base |
| judge | `./submit.sh judge --run <id> --judge-model <folder> --mode pairwise\|rubric\|code` | judge or code-test a model (1 GPU node) |
| tool | `./submit.sh tool export merge ...`, `./submit.sh tool data_tools clean ...` | CPU jobs: export, data cleaning |
| recommend | `./submit.sh recommend <model> [--tokens N --hours H] [--full]` | advice only; submits nothing |

Environment: `SLURM_ACCOUNT` (optional; looked up when unset), `BHASKERA_EXCLUDE=node1,node2` (keep jobs off nodes), `DRY_RUN=1` (every check, no sbatch).

## Commands

### bhaskera-train

Run a training job's Ray program (submit.sh and the dashboard call it inside the Slurm job).

```
train.py [-h] --config CONFIG [--num-workers NUM_WORKERS] [--max-failures MAX_FAILURES] [--storage-path STORAGE_PATH] [--no-dashboard] [--dashboard-port DASHBOARD_PORT]
```

ExaAI training launcher

| Option | Meaning |
|---|---|
| `--config CONFIG` | Path to YAML config |
| `--num-workers NUM_WORKERS` | Number of GPU workers (default: all visible GPUs) |
| `--max-failures MAX_FAILURES` | Ray fault tolerance — worker restart limit |
| `--storage-path STORAGE_PATH` | Ray Train storage path (overrides config) |
| `--no-dashboard` | Disable Ray Dashboard for this run (overrides config) |
| `--dashboard-port DASHBOARD_PORT` | Ray Dashboard port (overrides config) |

### bhaskera-tokenize

Turn raw data into the tokenised cache a recipe trains on.

```
bhaskera-tokenize [-h] --config CONFIG [--dataset DATASET] [--storage-path STORAGE_PATH] [--overwrite] [--num-workers NUM_WORKERS] [--split {train,val,both,none}] [--format FORMAT] [--train-path TRAIN_PATH] [--val-path VAL_PATH]
```

One-shot tokenization CLI. Tokenizes a dataset once and writes to disk. Subsequent runs with the same config return immediately (cache hit).

| Option | Meaning |
|---|---|
| `--config CONFIG` | Path to ExaAI YAML config |
| `--dataset DATASET` | Dataset name to tokenize (overrides config.data.name) |
| `--storage-path STORAGE_PATH` | Root directory for tokenized parquet cache (overrides config.data.cache_dir) |
| `--overwrite` | Force re-tokenization even if a valid cache exists |
| `--num-workers NUM_WORKERS` | Number of Ray CPU workers (overrides config.data.num_workers) |
| `--split {train,val,both,none}` | Which split(s) to tokenize. 'none' disables split handling. Only meaningful for the 'local' dataset. |
| `--format FORMAT` | Format renderer name: chatml \| alpaca \| sharegpt \| prompt_completion \| dolly \| qa \| scored_response \| tool_calling \| reasoning \| <custom>. Overrides config.data.format. |
| `--train-path TRAIN_PATH` | Path/dir/glob for train data (overrides config.data.train_path) |
| `--val-path VAL_PATH` | Path/dir/glob for val data (overrides config.data.val_path) |

### bhaskera-data

Check, clean, convert and mask personal data in data files.

```
bhaskera-data [-h] {inspect,clean,mix,convert,dedupe,filter,split} ...
```

Inspect, clean, convert and split a training file of any type (JSONL, JSON, CSV, TSV, Parquet, Arrow, text; .gz too).

#### bhaskera-data inspect

```
bhaskera-data inspect [-h] [--format FORMAT] [--text-split {file,paragraphs,lines}] [--tokenizer TOKENIZER] [--seq-len SEQ_LEN] [--preview PREVIEW] input
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `--format FORMAT` | chatml (default), alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning, or text (plain text) |
| `--text-split {file,paragraphs,lines}` | plain text files: one row per paragraph (default), line or file |
| `--tokenizer TOKENIZER` | model folder: exact token counts |
| `--seq-len SEQ_LEN` | flag rows longer than this many tokens (0: do not check) |
| `--preview PREVIEW` | show this many rendered rows |

#### bhaskera-data clean

```
bhaskera-data clean [-h] [--format FORMAT] [--text-split {file,paragraphs,lines}] [--tokenizer TOKENIZER] [--min-tokens MIN_TOKENS] [--max-tokens MAX_TOKENS] [--mask-pii] [--keep-without-answer] [--keep-duplicates] input output
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `output` | file to write (JSONL) |
| `--format FORMAT` | chatml (default), alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning, or text (plain text) |
| `--text-split {file,paragraphs,lines}` | plain text files: one row per paragraph (default), line or file |
| `--tokenizer TOKENIZER` | model folder: exact token counts |
| `--min-tokens MIN_TOKENS` | drop rows shorter than this (0: no limit) |
| `--max-tokens MAX_TOKENS` | drop rows longer than this (0: no limit) |
| `--mask-pii` | replace e-mail addresses, phone numbers, card numbers, IP addresses and secret keys |
| `--keep-without-answer` | keep rows that have no assistant reply |
| `--keep-duplicates` | keep repeated rows |

#### bhaskera-data mix

Shows what training on several tokenised folders at once would read, and prints the lines for the recipe.

```
bhaskera-data mix [-h] FOLDER[=WEIGHT] [FOLDER[=WEIGHT] ...]
```

| Option | Meaning |
|---|---|
| `FOLDER[=WEIGHT]` | tokenised training folders; give every one a weight, or none |

Example: `bhaskera-data mix cache/chat_train=70 cache/medical_train=30`

#### bhaskera-data convert

```
bhaskera-data convert [-h] [--text-split {file,paragraphs,lines}] input output
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `output` | file to write (JSONL) |
| `--text-split {file,paragraphs,lines}` | plain text files: one row per paragraph (default), line or file |

#### bhaskera-data dedupe

```
bhaskera-data dedupe [-h] [--format FORMAT] [--text-split {file,paragraphs,lines}] [--tokenizer TOKENIZER] input output
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `output` | file to write (JSONL) |
| `--format FORMAT` | chatml (default), alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning, or text (plain text) |
| `--text-split {file,paragraphs,lines}` | plain text files: one row per paragraph (default), line or file |
| `--tokenizer TOKENIZER` | model folder: exact token counts |

#### bhaskera-data filter

```
bhaskera-data filter [-h] [--format FORMAT] [--text-split {file,paragraphs,lines}] [--tokenizer TOKENIZER] [--min-tokens MIN_TOKENS] [--max-tokens MAX_TOKENS] [--keep-without-answer] input output
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `output` | file to write (JSONL) |
| `--format FORMAT` | chatml (default), alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning, or text (plain text) |
| `--text-split {file,paragraphs,lines}` | plain text files: one row per paragraph (default), line or file |
| `--tokenizer TOKENIZER` | model folder: exact token counts |
| `--min-tokens MIN_TOKENS` | drop rows shorter than this (0: no limit) |
| `--max-tokens MAX_TOKENS` | drop rows longer than this (0: no limit) |
| `--keep-without-answer` | keep rows that have no assistant reply |

#### bhaskera-data split

```
bhaskera-data split [-h] [--val-fraction VAL_FRACTION] [--seed SEED] [--train-out TRAIN_OUT] [--val-out VAL_OUT] input
```

| Option | Meaning |
|---|---|
| `input` | data file, folder or pattern (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, .gz) |
| `--val-fraction VAL_FRACTION` | share of rows for the validation file (default 0.02) |
| `--seed SEED` | random seed for the split |
| `--train-out TRAIN_OUT` | training file (default <input>.train.jsonl) |
| `--val-out VAL_OUT` | validation file (default <input>.val.jsonl) |

### bhaskera-evaluate

Benchmark a tuned model against its base: text benchmarks (run) and pictures, video or audio (media).

```
bhaskera-evaluate [-h] {run,prepare,init-task,review,show,where,media} ...
```

Benchmark a tuned model against its base model.

#### bhaskera-evaluate run

```
bhaskera-evaluate run [-h] [--run RUN] [--model MODEL] [--adapter ADAPTER] [--tasks TASKS] [--limit LIMIT] [--num-fewshot NUM_FEWSHOT] [--batch-size BATCH_SIZE] [--dtype DTYPE] [--4bit] [--device DEVICE] [--skip-base] [--tasks-dir TASKS_DIR] [--save-samples] [--samples-dir SAMPLES_DIR] [--out OUT] [--store STORE] [--mlflow]
```

| Option | Meaning |
|---|---|
| `--run RUN` | MLflow run id of the training run: finds the base model and the adapter, stores the result there |
| `--model MODEL` | base model folder |
| `--adapter ADAPTER` | adapter folder (adapter_config.json, adapter_model.safetensors) |
| `--tasks TASKS` | comma-separated harness tasks (default arc_easy,hellaswag) |
| `--limit LIMIT` | use only this many examples per task (quick check) |
| `--num-fewshot NUM_FEWSHOT` | worked examples shown before each question (default: each test's own) |
| `--batch-size BATCH_SIZE` | questions per GPU batch (default auto) |
| `--dtype DTYPE` | model precision (default bfloat16) |
| `--4bit` | load the base model in 4 bit (as QLoRA trained it) |
| `--device DEVICE` | device, for example cuda:0 (default: the first GPU) |
| `--skip-base` | evaluate only the tuned model |
| `--tasks-dir TASKS_DIR` | folder with your own task definitions (default: ./tasks or $BHASKERA_TASKS_DIR) |
| `--save-samples` | keep every example's prompt, answer and response, to review mistakes |
| `--samples-dir SAMPLES_DIR` | where --save-samples writes (default: <out>_samples) |
| `--out OUT` | file for the results (default lm_eval_results.json) |
| `--store STORE` | MLflow store (default ~/mlflow-runs) |
| `--mlflow` | store the result in a new MLflow run when --run is not given |

#### bhaskera-evaluate prepare

```
bhaskera-evaluate prepare [-h] [--tasks TASKS] [--tasks-dir TASKS_DIR]
```

| Option | Meaning |
|---|---|
| `--tasks TASKS` | comma-separated tests to download |
| `--tasks-dir TASKS_DIR` | folder of your own tests (default ./tasks) |

#### bhaskera-evaluate init-task

```
bhaskera-evaluate init-task [-h] --name NAME --data DATA [--question-field QUESTION_FIELD] [--answer-field ANSWER_FIELD] [--out OUT]
```

| Option | Meaning |
|---|---|
| `--name NAME` | name of the new test |
| `--data DATA` | JSONL file, one example per line |
| `--question-field QUESTION_FIELD` | field that holds the question (default question) |
| `--answer-field ANSWER_FIELD` | field that holds the answer (default answer) |
| `--out OUT` | folder for the task definition (default ./tasks) |

#### bhaskera-evaluate review

```
bhaskera-evaluate review [-h] [--show SHOW] [--threshold THRESHOLD] folder
```

| Option | Meaning |
|---|---|
| `folder` | the folder --save-samples wrote |
| `--show SHOW` | examples to print per group (default 3) |
| `--threshold THRESHOLD` | a score at or above this counts as right |

#### bhaskera-evaluate show

```
bhaskera-evaluate show [-h] file
```

| Option | Meaning |
|---|---|
| `file` | a results file written by run |

#### bhaskera-evaluate where

```
bhaskera-evaluate where [-h] [--store STORE] run
```

| Option | Meaning |
|---|---|
| `run` | a run id or a registered name (name, name:3, name@alias) |
| `--store STORE` | MLflow store (default: the usual one) |

#### bhaskera-evaluate media

```
bhaskera-evaluate media [-h] [--run RUN] [--model MODEL] [--adapter ADAPTER] --data DATA [--format FORMAT] [--format-options FORMAT_OPTIONS] [--media-root MEDIA_ROOT] [--limit LIMIT] [--max-tokens MAX_TOKENS] [--skip-base] [--out OUT] [--store STORE] [--mlflow]
```

| Option | Meaning |
|---|---|
| `--run RUN` | MLflow run id or registered name of the training run (finds the base model and the adapter) |
| `--model MODEL` | base model folder |
| `--adapter ADAPTER` | adapter folder |
| `--data DATA` | held-out examples (JSONL or JSON), in any layout the trainer reads |
| `--format FORMAT` | chatml (default), llava, caption, vqa, transcription or openai |
| `--format-options FORMAT_OPTIONS` | JSON, as data.format_options in a recipe |
| `--media-root MEDIA_ROOT` | folder for relative file paths (default: the data file's folder) |
| `--limit LIMIT` | use only the first N examples |
| `--max-tokens MAX_TOKENS` | longest answer, in tokens (default 128) |
| `--skip-base` | score only the tuned model |
| `--out OUT` | file for the results (default media_eval_results.json) |
| `--store STORE` | MLflow store (default: yours) |
| `--mlflow` | store the result in a new MLflow run when --run is not given |

### bhaskera-sweep

Try several values of a few options, one training job each, and rank the runs.

```
bhaskera-sweep [-h] {plan,submit,report} ...
```

Hyperparameter sweeps.

#### bhaskera-sweep plan

```
bhaskera-sweep plan [-h] spec
```

| Option | Meaning |
|---|---|
| `spec` | the sweep file (YAML) |

#### bhaskera-sweep submit

```
bhaskera-sweep submit [-h] spec
```

| Option | Meaning |
|---|---|
| `spec` | the sweep file (YAML) |

#### bhaskera-sweep report

```
bhaskera-sweep report [-h] [--store STORE] [--top TOP] name
```

| Option | Meaning |
|---|---|
| `name` | the sweep's name |
| `--store STORE` | MLflow store (default: ~/mlflow-runs) |
| `--top TOP` | how many runs to list (default 20) |

### bhaskera-dashboard

The ExaAI page (Train, Serve, Evaluate, Registry, Monitor) and MLflow, with the tunnel command for your laptop.

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

Manage the MLflow UI for ExaAI training runs.

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard start

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard stop

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard status

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard tunnel

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard ray

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard ssh-config

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

#### bhaskera-dashboard portal

```
bhaskera-dashboard [-h] [--login-port PORT] [--job ID] [--ray-port RAY_PORT] [--info] [--store URI] [--port PORT] [--login-node HOSTNAME] [--stay] [--node LOGIN_NODE] [--user USER] [--bind ADDRESS] [--hub-port PORT] [--api-port PORT] [--stop] [--no-save] [-v] [{start,stop,status,tunnel,ray,ssh-config,portal}]
```

| Option | Meaning |
|---|---|
| `--login-port PORT` | SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT). |
| `--job ID` | Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued). |
| `--ray-port RAY_PORT` | Port on your laptop for the Ray Dashboard in the printed command (default: 8265). |
| `--info` | With 'ray': only print the laptop command, do not wait for a job. |
| `--store URI` | MLflow file-store path (default: ~/mlflow-runs). Env override: MLFLOW_TRACKING_URI. |
| `--port PORT` | Port for the MLflow UI (default: 5000). Env override: MLFLOW_PORT. |
| `--login-node HOSTNAME` | Login-node hostname to print in the ssh -L command (default: current hostname). |
| `--stay` | With 'ray': do not move to a login node with internet when this one has none. |
| `--node LOGIN_NODE` | With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in and goes on to that node. |
| `--user USER` | SSH username for the tunnel command (default: omitted). |
| `--bind ADDRESS` | 'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1. |
| `--hub-port PORT` | the port the page listens on ('ray': the one the tunnel command forwards to; set by that command). |
| `--api-port PORT` | 'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command. |
| `--stop` | With 'ray': stop the running dashboard, for everybody who uses this account. |
| `--no-save` | Do not persist config to ~/.bhaskera/mlflow-ui.json. |
| `-v, --verbose` | Enable debug logging. |

### bhaskera-preflight

Check a recipe before it is queued: model, data, memory, GPUs.

```
preflight.py [-h] --config CONFIG [--num-gpus NUM_GPUS] [--gpu-mem-gb GPU_MEM_GB]
```

Preflight checks for an ExaAI training config

| Option | Meaning |
|---|---|
| `--config CONFIG` | the recipe to check |
| `--num-gpus NUM_GPUS` | planned GPU count (default: show a table) |
| `--gpu-mem-gb GPU_MEM_GB` | per-GPU memory in GB (default: gpu_mem_gb of the cluster profile, else 80) |

It takes a few seconds on a login node. The tokenizer is read straight from its `tokenizer.json`; the full transformers
library is loaded only for a model that brings its own tokenizer code, and a pass is remembered. A tokenized dataset
built from another copy of the same model (identical tokenizer files, or a model folder that was moved) passes without
a warning.

### bhaskera-nodes

Nodes that earlier jobs found faulty; future jobs stay off them.

```
bhaskera-nodes [-h] [--extra EXTRA] [{list,exclude,forget}] [host]
```

Nodes that ExaAI jobs found faulty.

| Option | Meaning |
|---|---|
| `host` | the node name, for exclude and forget |
| `--extra EXTRA` | exclude: nodes to add to the output |

#### bhaskera-nodes list

```
bhaskera-nodes [-h] [--extra EXTRA] [{list,exclude,forget}] [host]
```

| Option | Meaning |
|---|---|
| `host` | the node name, for exclude and forget |
| `--extra EXTRA` | exclude: nodes to add to the output |

#### bhaskera-nodes exclude

```
bhaskera-nodes [-h] [--extra EXTRA] [{list,exclude,forget}] [host]
```

| Option | Meaning |
|---|---|
| `host` | the node name, for exclude and forget |
| `--extra EXTRA` | exclude: nodes to add to the output |

#### bhaskera-nodes forget

```
bhaskera-nodes [-h] [--extra EXTRA] [{list,exclude,forget}] [host]
```

| Option | Meaning |
|---|---|
| `host` | the node name, for exclude and forget |
| `--extra EXTRA` | exclude: nodes to add to the output |

### bhaskera-diag

Check the GPUs of a job: every worker joins one NCCL group, a bfloat16 all-reduce gives the right answer, and the
all-reduce bandwidth is measured. Run it inside a job where Ray is running.

```
bhaskera-diag [-h] [--num-workers NUM_WORKERS] [--mb MB] [--iters ITERS]
```

| Option | Meaning |
|---|---|
| `--num-workers NUM_WORKERS` | how many GPU workers to check (default: every GPU Ray sees) |
| `--mb MB` | size of the all-reduce buffer in MB (default 256) |
| `--iters ITERS` | timed all-reduce calls, after 3 warm-up calls (default 20) |

Example, 2 nodes with 2 A100s each on PARAM Rudra:

```
  ExaAI diagnostics PASSED
  Workers    : 4 GPUs on 2 node(s): cbgpu0032, cbgpu0033
  GPU        : NVIDIA A100 80GB PCIe (79 GB)
  All-reduce : 256 MB in float32, 20 times after 3 warm-up calls, 47.3 ms each
  Bandwidth  : bus 8.5 GB/s, algorithm 5.7 GB/s (between nodes)
```

*Bus* bandwidth is the figure nccl-tests reports, so it can be held against the network's rate. On PARAM Rudra each node
has one 100 Gb/s InfiniBand port (12.5 GB/s), and 8.5 to 9 GB/s between nodes is normal. Inside one node the two PCIe
A100s talk through host memory, about 7 GB/s. To see which network NCCL picked, run it with `NCCL_DEBUG=INFO`; the log
says `Using network IB` when it uses InfiniBand. A FAILED line, and exit code 1, means a worker could not join or the
answer was wrong.

### bhaskera-diagnose

Say how a job ended and, when it failed, why and on which node, from its log. Every answer quotes the log line it is
based on, with its line number, so you can check it.

```
bhaskera-diagnose [-h] [--map MAP] [--no-remember] [--json] log
```

| Option | Meaning |
|---|---|
| `log` | the job log file |
| `--map MAP` | JSON file {infiniband address: node}, written by the node check |
| `--no-remember` | do not put faulty nodes on the list |
| `--json` | print the result as JSON: how the job ended, each cause with its log line, and the first error |

It first tells apart a job that finished, one that was cancelled, and one the node check stopped before training. Only
then does it look for a cause. When no known cause matches, it points at the first real error in the log (warnings are
skipped). Training jobs run it by themselves when they fail.

```
$ bhaskera-diagnose ~/bhaskera-runs/logs/my-run_vb_139982.out
=== how the job ended ===
  The job was cancelled at 2026-12-04 15:20:56 (by Cancel on the page or scancel), not by an error.
    log line 256: [2026-12-04T15:20:56.243] error: *** STEP 139982.2 ON cbgpu0131 CANCELLED AT 2026-12-04T15:20:56 ...
```

### Shared memory left on a node

Jobs that are killed (cancelled, failed, out of time) cannot remove their shared-memory files in `/dev/shm`, and those
files hold the node's memory until the staff clear them. ExaAI's job scripts run each node's part of a training,
evaluation or serving job through `python -m bhaskera.launcher.shmclean -- <command>`. When the command ends, however it
ends, it removes the files in `/dev/shm` that are yours, were made during the job and are no longer open, and prints
`=== freed N MB of shared memory ... ===`. It leaves everything alone while another job of yours runs on the same node,
because those files could not be told apart. `BHASKERA_SHM_CLEAN=0` turns it off.

### bhaskera-infer

Generate text with a model and an adapter on one GPU (quick check).

```
bhaskera-infer [-h] [--config CONFIG] [--model MODEL] [--device DEVICE] (--prompt PROMPT | --prompt-file FILE) [--max-new-tokens MAX_NEW_TOKENS] [--temperature TEMPERATURE] [--top-p TOP_P] [--top-k TOP_K] [--no-sample] [--kv-cache {static,turboquant,none}] [--key-bits KEY_BITS] [--value-bits VALUE_BITS] [--residual-window RESIDUAL_WINDOW] [--speculative] [--draft-model DRAFT_MODEL] [--num-draft-tokens NUM_DRAFT_TOKENS] [--show-thinking] [--system-prompt SYSTEM_PROMPT] [--output-file FILE] [--return-full] [--torch-compile] [--verbose]
```

ExaAI LLM inference engine CLI

| Option | Meaning |
|---|---|
| `--config CONFIG` | Path to ExaAI YAML config (default: None) |
| `--model MODEL` | HuggingFace model id (overrides config) (default: None) |
| `--device DEVICE` | Device: auto \| cuda \| cpu \| mps (default: auto) |
| `--prompt PROMPT` | Single prompt string (default: None) |
| `--prompt-file FILE` | File with one prompt per line (default: None) |
| `--max-new-tokens MAX_NEW_TOKENS` | longest answer, in tokens (default: None) |
| `--temperature TEMPERATURE` | sampling temperature (default: None) |
| `--top-p TOP_P` | nucleus sampling threshold (default: None) |
| `--top-k TOP_K` | sample among the k likeliest tokens (default: None) |
| `--no-sample` | Greedy decoding (overrides do_sample=true in config) (default: False) |
| `--kv-cache {static,turboquant,none}` | key/value cache: static, turboquant (compressed) or none (default: None) |
| `--key-bits KEY_BITS` | TurboQuant: bits per key value (default: None) |
| `--value-bits VALUE_BITS` | TurboQuant: bits per value entry (default: None) |
| `--residual-window RESIDUAL_WINDOW` | TurboQuant: newest tokens kept uncompressed (default: None) |
| `--speculative` | speculative decoding with a draft model (default: False) |
| `--draft-model DRAFT_MODEL` | folder of the draft model (default: None) |
| `--num-draft-tokens NUM_DRAFT_TOKENS` | tokens the draft model proposes per step (default: None) |
| `--show-thinking` | Print <think> reasoning block (Param2 / thinking models) (default: False) |
| `--system-prompt SYSTEM_PROMPT` | System prompt injected for chat-template models (default: You are a helpful assistant.) |
| `--output-file FILE` | Write full raw output to file (one response per line) (default: None) |
| `--return-full` | Include the prompt in the output (default: False) |
| `--torch-compile` | compile the model first (slow start, faster answers) (default: False) |
| `--verbose, -v` | print more detail (default: False) |

### bhaskera-gateway

Share served models with other people: API keys, limits and load balancing. See [Sharing a model](sharing.md).

| Command | What it does |
|---|---|
| `run [--host H] [--port P] [--cert C --key K] [--allow-http] [--per-server N] [--trusted-proxy ADDRESS]` | start the gateway (this machine only, unless `--host` is given) |
| `stop` | stop the gateway, whichever login node it runs on |
| `users add\|set\|off\|on\|remove <name>`, `users list` | people and their limits |
| `keys create <name>`, `keys rotate\|revoke <key id>`, `keys list` | API keys |
| `usage [--days N]` | requests and tokens per person |
| `monitor [--period hour\|day\|week\|month] [--user NAME] [--model NAME] [--requests N]` | speed, load, failures and warnings, and the last N requests |
| `servers` | chat servers running now |
| `audit [--last N]` | changes to people and keys |

### python -m bhaskera.launcher.register

Keep a trained model under a name, with versions, aliases and notes (MLflow registry).

```
bhaskera-register [-h] {add,list,resolve,show} ...
```

Save trained models in the MLflow model registry.

#### python -m bhaskera.launcher.register add

```
bhaskera-register add [-h] [--store STORE] --run RUN --name NAME [--alias ALIAS] [--note NOTE]
```

| Option | Meaning |
|---|---|
| `--store STORE` | MLflow store (default ~/mlflow-runs) |
| `--run RUN` | MLflow run id of the trained run |
| `--name NAME` | model name to register under |
| `--alias ALIAS` | point this alias (for example champion) at the new version |
| `--note NOTE` | a hand-off note kept with the version: what it is for, the data, known limits |

#### python -m bhaskera.launcher.register list

```
bhaskera-register list [-h] [--store STORE]
```

| Option | Meaning |
|---|---|
| `--store STORE` | MLflow store (default ~/mlflow-runs) |

#### python -m bhaskera.launcher.register resolve

```
bhaskera-register resolve [-h] [--store STORE] ref
```

| Option | Meaning |
|---|---|
| `ref` | name, name:version or name@alias |
| `--store STORE` | MLflow store (default ~/mlflow-runs) |

#### python -m bhaskera.launcher.register show

```
bhaskera-register show [-h] [--store STORE] ref
```

| Option | Meaning |
|---|---|
| `ref` | name, name:version or name@alias |
| `--store STORE` | MLflow store (default ~/mlflow-runs) |

### python -m bhaskera.launcher.export

Write a merged Hugging Face folder (adapter added in) or a full fine-tune's folder.

```
export.py [-h] {merge,adapter,full} ...
```

Export a trained model as a Hugging Face model folder. `merge --run` takes any trained run: for a run that trained every weight,
it writes that model as it is. `adapter` also reads the checkpoints of the pipeline method.

#### python -m bhaskera.launcher.export merge

```
export.py merge [-h] [--run RUN] [--model MODEL] [--adapter ADAPTER] --out OUT [--store STORE] [--check]
```

| Option | Meaning |
|---|---|
| `--run RUN` | an MLflow run id or a registry name (name, name:3, name@champion) |
| `--model MODEL` | base model folder (with --adapter) |
| `--adapter ADAPTER` | adapter folder (with --model) |
| `--out OUT` | folder to write |
| `--store STORE` | MLflow store (default: the usual one) |
| `--check` | afterwards compare answers of base + adapter and the merged folder (loads both: small models only) |

#### python -m bhaskera.launcher.export adapter

```
export.py adapter [-h] --checkpoint CHECKPOINT --config CONFIG --out OUT [--all]
```

| Option | Meaning |
|---|---|
| `--checkpoint CHECKPOINT` | the run's checkpoint folder (checkpoint.save_dir) |
| `--config CONFIG` | the recipe the run used |
| `--out OUT` | folder to write |
| `--all` | every completed checkpoint, each into <out>/step_N (default: the newest) |

#### python -m bhaskera.launcher.export full

```
export.py full [-h] [--run RUN] [--store STORE] [--checkpoint CHECKPOINT] [--config CONFIG] [--model MODEL] --out OUT [--all]
```

| Option | Meaning |
|---|---|
| `--run RUN` | an MLflow run id or a registry name (instead of --checkpoint) |
| `--store STORE` | MLflow store (default: the usual one) |
| `--checkpoint CHECKPOINT` | the run's checkpoint folder (checkpoint.save_dir) |
| `--config CONFIG` | the training yaml (names the base model) |
| `--model MODEL` | base model folder (instead of --config) |
| `--out OUT` | folder to write |
| `--all` | every completed checkpoint, each into <out>/step_N (default: the newest) |

### python -m bhaskera.launcher.recommend

Advice: method, parallelism, nodes and the recipe to start from.

```
recommend.py [-h] [--params PARAMS] [--active ACTIVE] [--moe] [--full] [--tokens TOKENS] [--hours HOURS] [--nodes NODES] [--gpu-mem GPU_MEM] [--gpus-per-node GPUS_PER_NODE] [--peak-tflops PEAK_TFLOPS] [--json] [--serve] [--context CONTEXT] [--users USERS] [model]
```

Recommend a way to fine-tune a model on this cluster.

| Option | Meaning |
|---|---|
| `model` | a downloaded model folder, or a name such as Qwen/Qwen3-14B |
| `--params PARAMS` | parameters in billions (when the folder or name does not say) |
| `--active ACTIVE` | active parameters in billions for a mixture of experts |
| `--moe` | the model is a mixture of experts |
| `--full` | full fine-tuning instead of LoRA |
| `--tokens TOKENS` | training tokens (for a time estimate), e.g. 1.2e9 |
| `--hours HOURS` | the time you can wait: a node count is suggested |
| `--nodes NODES` | the node count you plan: a time is estimated |
| `--gpu-mem GPU_MEM` | memory of one GPU in GB (default: the cluster profile, else 80) |
| `--gpus-per-node GPUS_PER_NODE` | GPUs per node (default: from the cluster profile) |
| `--peak-tflops PEAK_TFLOPS` | bf16 peak of one GPU (default: the cluster profile) |
| `--json` | print the answer as JSON |
| `--serve` | recommend how to serve the model (Ray Serve or vLLM, GPUs and nodes) instead of how to train it |
| `--context CONTEXT` | --serve: the longest conversation in tokens |
| `--users USERS` | --serve: questions at the same time |

### python -m bhaskera.launcher.serve

A chat server for a trained model (Ray Serve, vLLM or plain transformers).

```
bhaskera-serve [-h] [--run RUN] [--model MODEL] [--adapter ADAPTER] [--store STORE] [--port PORT] [--dtype DTYPE] [--4bit] [--max-new-tokens-cap CAP] [--trust-remote-code] [--engine {ray,vllm,auto,transformers}] [--replicas REPLICAS] [--tensor-parallel TP] [--gpus GPUS] [--nodes NODES] [--max-model-len MAX_LEN] [--context-len CONTEXT_LEN] [--users USERS] [--auto-restart] [--share NAME] [--tool-parser PARSER] [--reasoning-parser PARSER] [--speculative] [--cpu-cache [GIB]]
```

Chat with a fine-tuned model.

| Option | Meaning |
|---|---|
| `--run RUN` | MLflow run id of the training run (finds the base model and the adapter) |
| `--model MODEL` | base model folder |
| `--adapter ADAPTER` | adapter folder |
| `--store STORE` | MLflow store that holds the run (default: yours) |
| `--port PORT` | default: 8000 + (Slurm job id mod 1000) |
| `--dtype DTYPE` | model precision (default bfloat16) |
| `--4bit` | load the base model in 4 bits (less memory, a little less accurate) |
| `--max-new-tokens-cap CAP` | longest answer the server allows, in tokens (default 1024, or 16384 for people with an API key) |
| `--trust-remote-code` | allow the model's own Python code |
| `--engine {ray,vllm,auto,transformers}` | ray (default): Ray Serve, one copy of the model per GPU, several answers at once, every feature; vllm: batching and paged attention, and the way to serve a model that needs several nodes; auto: pick one from the model and --context-len (see serve_pick.py); transformers: one plain copy, one answer at a time |
| `--replicas REPLICAS` | copies of the model (default: one per GPU with ray, one with the others) |
| `--tensor-parallel TP` | GPUs one copy of the model uses (default 1; all GPUs of a node for a model split over several nodes) |
| `--gpus GPUS` | GPUs to use on each node: as many copies of the model as fit, `--tensor-parallel` GPUs each |
| `--nodes NODES` | nodes of the job (the model is split over them with vllm; ray spreads copies over them) |
| `--max-model-len MAX_LEN` | vllm: longest conversation in tokens (default: the model's) |
| `--context-len CONTEXT_LEN` | auto: the longest conversation you need, in tokens |
| `--users USERS` | auto: questions at the same time |
| `--auto-restart` | start the server again, for the time it had left, if it crashes or its node fails |
| `--share NAME` | let other people use this model under NAME, through `bhaskera-gateway` and their API keys (runs on vLLM) |
| `--tool-parser PARSER` | with `--share` and vLLM: how the model writes tool calls, as a vLLM parser name, or `none` (default: read from the model) |
| `--reasoning-parser PARSER` | vLLM: how the model marks its thinking, which is then kept apart from the answer, as a vLLM parser name, or `none` (default: read from the model) |
| `--speculative` | vLLM, one node: guess the next words from the conversation; faster when answers repeat it, as in editing code or summarising, but slower for free writing with many people at once |
| `--cpu-cache [GIB]` | vLLM, one node: keep earlier conversations in this much CPU memory, so that long ones continue faster (without a number: a quarter of the node's memory) |

### python -m bhaskera.launcher.serve_pick

Which serving engine and layout fit a model, a context length and a number of users.

```
serve_pick.py [-h] [--params PARAMS] [--moe] [--multimodal] [--context CONTEXT] [--users USERS] [--gpus-per-node GPUS_PER_NODE] [--gpu-mem GPU_MEM] [--json] [model]
```

Recommend a serving engine (Ray Serve or vLLM) for a model and a conversation length.

| Option | Meaning |
|---|---|
| `model` | a model folder or name |
| `--params PARAMS` | model size in billions of parameters |
| `--moe` | the model is a mixture of experts |
| `--multimodal` | the model reads images, video or audio |
| `--context CONTEXT` | the longest conversation in tokens (default 4096) |
| `--users USERS` | questions at the same time |
| `--gpus-per-node GPUS_PER_NODE` | GPUs per node (default: from the cluster profile) |
| `--gpu-mem GPU_MEM` | memory of one GPU in GB (default: from the cluster profile) |
| `--json` | print the answer as JSON |

### python -m bhaskera.launcher.judge

A stronger model judges the tuned model's answers (pairwise or rubric).

```
judge.py [-h] {run} ...
```

Model-as-judge evaluation.

#### python -m bhaskera.launcher.judge run

```
judge.py run [-h] --prompts PROMPTS [--url URL] [--tuned-url TUNED_URL] [--base-url BASE_URL] [--answers ANSWERS] --judge-url JUDGE_URL [--judge-model JUDGE_MODEL] [--judge-key JUDGE_KEY] [--rubric] [--limit LIMIT] [--max-tokens MAX_TOKENS] [--out OUT] [--mlflow-run MLFLOW_RUN]
```

| Option | Meaning |
|---|---|
| `--prompts PROMPTS` | JSONL file of questions |
| `--url URL` | ExaAI chat server of the tuned model (the base answer is the same server, adapter off) |
| `--tuned-url TUNED_URL` | chat server of the tuned model |
| `--base-url BASE_URL` | chat server of the base model |
| `--answers ANSWERS` | a file with prompt, base and tuned fields instead of servers |
| `--judge-url JUDGE_URL` | chat server of the judge model |
| `--judge-model JUDGE_MODEL` | the judge's model name, if its server needs one |
| `--judge-key JUDGE_KEY` | API key for the judge endpoint, if it needs one |
| `--rubric` | score each answer 1-10 instead of comparing |
| `--limit LIMIT` | judge only the first N questions |
| `--max-tokens MAX_TOKENS` | length of the answers asked for |
| `--out OUT` | folder for the report (default judged) |
| `--mlflow-run MLFLOW_RUN` | log the result with this training run |

### python -m bhaskera.launcher.codetests

Code tasks run in a sandbox to score a code model.

```
codetests.py [-h] {run} ...
```

Code tests: base against tuned model.

#### python -m bhaskera.launcher.codetests run

```
codetests.py run [-h] --tasks TASKS [--url URL] [--tuned-url TUNED_URL] [--base-url BASE_URL] [--answers ANSWERS] [--allow-run-code] [--timeout TIMEOUT] [--memory-mb MEMORY_MB] [--limit LIMIT] [--max-tokens MAX_TOKENS] [--out OUT] [--mlflow-run MLFLOW_RUN]
```

| Option | Meaning |
|---|---|
| `--tasks TASKS` | JSONL file of code tasks with their tests |
| `--url URL` | chat server to test (one model) |
| `--tuned-url TUNED_URL` | chat server of the tuned model |
| `--base-url BASE_URL` | chat server of the base model |
| `--answers ANSWERS` | a file with id, base and tuned fields instead of servers |
| `--allow-run-code` | confirm that code written by a model may be run here |
| `--timeout TIMEOUT` | seconds per program |
| `--memory-mb MEMORY_MB` | memory limit for each program, in MB (default 2048) |
| `--limit LIMIT` | test only the first N tasks (0: all) |
| `--max-tokens MAX_TOKENS` | longest answer the model may write (default 768) |
| `--out OUT` | folder for the report (default codetests) |
| `--mlflow-run MLFLOW_RUN` | MLflow run to store the scores with |

### python -m bhaskera.launcher.resume

Continue a stopped run from its last (or an earlier) checkpoint.

```
bhaskera-resume [-h] {show,plan} ...
```

Continue a run that stopped half way.

#### python -m bhaskera.launcher.resume show

```
bhaskera-resume show [-h] --run RUN [--store STORE]
```

| Option | Meaning |
|---|---|
| `--run RUN` | MLflow run id |
| `--store STORE` | MLflow store (default: yours) |

#### python -m bhaskera.launcher.resume plan

```
bhaskera-resume plan [-h] --run RUN [--store STORE] [--step STEP] [--nodes NODES] [--hours HOURS] [--submit-dir SUBMIT_DIR]
```

| Option | Meaning |
|---|---|
| `--run RUN` | MLflow run id |
| `--store STORE` | MLflow store (default: yours) |
| `--step STEP` | resume from this checkpoint instead of the latest |
| `--nodes NODES` | nodes for the resumed job (0: as before) |
| `--hours HOURS` | hours for the resumed job (0: as before) |
| `--submit-dir SUBMIT_DIR` | the folder the job will be submitted from (submit.sh passes its own) |

### python -m bhaskera.launcher.autorestart

Automatic restart after a node fault (used inside the job).

```
autorestart.py [-h] {decide,resubmit} ...
```

Decide whether a failed job is restarted by itself.

#### python -m bhaskera.launcher.autorestart decide

```
autorestart.py decide [-h] --log LOG [--config CONFIG] [--job JOB] [--restarts RESTARTS] [--max-restarts MAX_RESTARTS] [--map MAP] [--submit-dir SUBMIT_DIR]
```

| Option | Meaning |
|---|---|
| `--log LOG` | the failed job's log file |
| `--config CONFIG` | the recipe the job ran |
| `--job JOB` | Slurm job id |
| `--restarts RESTARTS` | restarts so far in this chain |
| `--max-restarts MAX_RESTARTS` | most restarts in a row (default 2) |
| `--map MAP` | JSON file {infiniband address: node}, written by the node check |
| `--submit-dir SUBMIT_DIR` | folder the job was submitted from |

#### python -m bhaskera.launcher.autorestart resubmit

```
autorestart.py resubmit [-h] --job JOB [--exclude EXCLUDE] [--restarts RESTARTS]
```

| Option | Meaning |
|---|---|
| `--job JOB` | Slurm job id |
| `--exclude EXCLUDE` | nodes to keep the new job off, comma separated |
| `--restarts RESTARTS` | restarts so far in this chain |

### python -m bhaskera.launcher.nodecheck

Test every node of a job before training starts.

```
bhaskera-nodecheck [-h] [--gpus GPUS] [--nodes NODES] [--save-map SAVE_MAP] [{check,summarize}]
```

| Option | Meaning |
|---|---|
| `--gpus GPUS` | GPUs each node should have (default 2) |
| `--nodes NODES` | summarize: number of nodes that should have answered |
| `--save-map SAVE_MAP` | summarize: write {infiniband address: host} to this file |

#### python -m bhaskera.launcher.nodecheck check

```
bhaskera-nodecheck [-h] [--gpus GPUS] [--nodes NODES] [--save-map SAVE_MAP] [{check,summarize}]
```

| Option | Meaning |
|---|---|
| `--gpus GPUS` | GPUs each node should have (default 2) |
| `--nodes NODES` | summarize: number of nodes that should have answered |
| `--save-map SAVE_MAP` | summarize: write {infiniband address: host} to this file |

#### python -m bhaskera.launcher.nodecheck summarize

```
bhaskera-nodecheck [-h] [--gpus GPUS] [--nodes NODES] [--save-map SAVE_MAP] [{check,summarize}]
```

| Option | Meaning |
|---|---|
| `--gpus GPUS` | GPUs each node should have (default 2) |
| `--nodes NODES` | summarize: number of nodes that should have answered |
| `--save-map SAVE_MAP` | summarize: write {infiniband address: host} to this file |

### python -m bhaskera.launcher.fetch

Download Hugging Face models and datasets named in a recipe (login node).

```
python -m bhaskera.launcher.fetch <recipe.yaml>
```

Downloads the Hugging Face models and datasets a recipe names (`model.name: Qwen/Qwen3-1.7B`, `data.train_path: hf://owner/dataset[@revision]`) into your run folder and prints the path of a resolved copy of the recipe that points at the folders. `submit.sh` runs it for you. `BHASKERA_NO_FETCH=1` only plans: it exits with 10 when something would be downloaded.

### python -m bhaskera.downloads

Download models and datasets, and keep dataset versions.

```
python -m bhaskera.downloads [-h] {run,online,preview,get} ...
```

Download a model or dataset from Hugging Face (also used by the dashboard).

#### python -m bhaskera.downloads run

```
python -m bhaskera.downloads run [-h] --kind {model,dataset} --repo REPO [--revision REVISION] --target TARGET
```

| Option | Meaning |
|---|---|
| `--kind {model,dataset}` | model or dataset |
| `--repo REPO` | Hugging Face name, for example Qwen/Qwen3-14B |
| `--revision REVISION` | branch, tag or commit (default main) |
| `--target TARGET` | folder to download into |

#### python -m bhaskera.downloads online

```
python -m bhaskera.downloads online [-h]
```

#### python -m bhaskera.downloads preview

```
python -m bhaskera.downloads preview [-h] --kind {model,dataset} --repo REPO [--revision REVISION]
```

| Option | Meaning |
|---|---|
| `--kind {model,dataset}` | model or dataset |
| `--repo REPO` | Hugging Face name, for example Qwen/Qwen3-14B |
| `--revision REVISION` | branch, tag or commit (default main) |

#### python -m bhaskera.downloads get

```
python -m bhaskera.downloads get [-h] --kind {model,dataset} --repo REPO [--revision REVISION] --target TARGET
```

| Option | Meaning |
|---|---|
| `--kind {model,dataset}` | model or dataset |
| `--repo REPO` | Hugging Face name, for example Qwen/Qwen3-14B |
| `--revision REVISION` | branch, tag or commit (default main) |
| `--target TARGET` | folder to download into |

## Recipe settings

Every setting a recipe (the YAML file you train from) can hold, in the order of the config file. Write a key under its section: `training.distributed.fsdp.cpu_offload: true` is

```yaml
training:
  distributed:
    fsdp:
      cpu_offload: true
```

The same keys are under **All settings** in the dashboard's Create recipe dialog, and `bhaskera-preflight` warns about a key that does nothing (`BHASKERA_STRICT_CONFIG=1` makes that an error). The starter recipes are in `configs/` and the tested ones in `slurm/recipes/`.

### model

| Key | Type | Default | What it does |
|---|---|---|---|
| `name` | str | `tiiuae/falcon-7b` | Hugging Face model: a folder on disk, or a repo id that submit.sh downloads first |
| `dtype` | str | `bfloat16` | weights' dtype: bfloat16 (default), float16 or float32 |
| `attn_impl` | str | – | attention kernel: flash_attention_2, sdpa or eager (None: the model's default) |
| `trust_remote_code` | bool | false | allow a model's own Python code from its folder (needed by some models) |
| `use_liger_kernel` | bool | true | fused Liger kernels for RMSNorm, RoPE, SwiGLU and the loss (text models; needs a C compiler on the node) |
| `fused_linear_ce` | bool | true | where Liger is not applied (multimodal models, model types Liger does not know, `use_liger_kernel: false`): the LM head computes the loss in chunks and the full [tokens, vocab] logits are never made. Same loss and step time, several GB less memory |
| `quantization` | str | `none` | "qlora": load the frozen base in 4-bit NF4 (bitsandbytes), DDP only. See models/quantization.py. |
| `kind` | str | `auto` | "causal_lm" \| "multimodal" \| "auto". auto picks multimodal when the model config declares an encoder (vision_config, audio_config: Qwen3-VL, Qwen2.5-Omni and similar). "image_text" is accepted as an alias of multimodal. |
| `freeze_encoders` | list | `["all"]` | Multimodal models: encoders kept frozen (no gradients, no optimizer state): a list of vision / audio, or ["all"]. With LoRA an encoder is frozen anyway unless it is in lora.encoders. |

### data

| Key | Type | Default | What it does |
|---|---|---|---|
| `name` | str | `ultrachat` | dataset: local (your files, see train_path), ultrachat, openassistant, or a Hugging Face dataset id |
| `seq_len` | int | `2048` | tokens per training row; longer rows are cut |
| `num_workers` | int | `4` | Ray CPU workers that tokenise the data |
| `tokenized_path` | str | – | a ready tokenised cache to train on (written by bhaskera-tokenize); skips tokenising |
| `mix` | list | `[]` | several tokenised folders instead of `tokenized_path`: a list of `{path, weight}`. The weights are shares of the training rows; leave all of them out to read every row once |
| `cache_dir` | str | – | where tokenised caches are written (one folder per data + tokenizer + settings) |
| `overwrite_cache` | bool | false | tokenise again even when a matching cache exists |
| `tokenize_batch_size` | int | `128` | rows tokenised per batch by each worker |
| `tokenize_compression` | str | `snappy` | snappy \| zstd \| none |
| `prefetch_batches` | int | `2` | training batches prepared ahead of the GPU |
| `local_shuffle_buffer_multiplier` | int | `10` | shuffle buffer per worker, in batches (batch_size x this, at least 1000 rows) |
| `pack_sequences` | bool | false | the cache is already packed (fixed length, no padding): an all-ones attention mask is made when it has none |
| `runtime_packing` | bool | false | Runtime packing of a padded cache (data/packing.py): several examples per seq_len row, boundaries via position_ids. Distinct from pack_sequences above, which only synthesizes masks for caches that are already packed. |
| `packing_window_rows` | int | `2048` | rows packed together per Ray Data batch |
| `modalities` | list | `["text"]` | Which kinds of input a row can carry: any of text, image, video, audio (default [text]). |
| `media_root` | str | – | prefix for relative image / video / audio paths |
| `image_root` | str | – | older name of media_root (used when media_root is unset) |
| `loss_on` | str | `assistant` | "assistant" (default): the loss covers the answers only (assistant turns, with their end-of-turn token; the answer part of alpaca, qa, dolly, prompt_completion and scored_response rows). "all": every token, prompts included. Plain text without a `format`, and `format_options.chunk`, always train on every token. Media placeholders are never trained on. Caches made before text rows were masked still load and train on every token; tokenize again for answers only. |
| `video_fps` | float | – | frames sampled per second (processor default if None) |
| `video_max_frames` | int | – | most frames taken from one clip (processor default if None) |
| `video_max_pixels` | int | – | pixel budget for a whole clip (frames x H x W) |
| `audio_max_seconds` | float | – | clips are cut to this length |
| `image_min_pixels` | int | – | per-image resolution bounds (processor default if None) |
| `image_max_pixels` | int | – | largest picture size in pixels; bigger pictures are scaled down (processor default if None) |
| `image_workers` | int | `4` | threads loading media per GPU worker (all modalities) |
| `image_prefetch_batches` | int | `2` | batches of pixels prepared ahead of the GPU |
| `format` | str | – | Name of a registered format renderer (chatml, alpaca, sharegpt, or whatever you @register_format yourself). When set, TokenizerActor renders each row to a single string before tokenising. |
| `format_options` | dict | `{}` | Free-form dict passed to the renderer. Hashed into the cache key, so changing it triggers a re-tokenize automatically. |
| `path` | str | – | Local data sources (used by the "local" dataset and the tokenize CLI). Each may be a single file, a directory, or a glob pattern. single-source shorthand (used as train) |
| `train_path` | str | – | training data: a file, a folder or a glob (hf://owner/dataset downloads one) |
| `val_path` | str | – | validation data, same forms as train_path; used for eval loss |
| `class_names` | list | `[]` | Image classifiers (model.kind: image_classifier): the class names, in label-id order. Read from the training file by the launcher when not given; listing them fixes the order (and so the label ids) across runs. |
| `val_tokenized_path` | str | – | Optional pre-tokenized validation set, populated by bhaskera-tokenize when run with --split both. Loaded by the trainer alongside tokenized_path. (Wire this into your training loop where it makes sense — see launcher/train.py.) |
| `column_map` | dict | `{}` | For tokenized_path datasets that didn't come from bhaskera-tokenize (e.g. a teammate's own packing script). |

### lora

| Key | Type | Default | What it does |
|---|---|---|---|
| `enabled` | bool | false | train a LoRA adapter instead of every weight |
| `r` | int | `16` | adapter rank |
| `alpha` | int | `32` | adapter scale (the update is multiplied by alpha / r) |
| `dropout` | float | `0.05` | dropout on the adapter input |
| `target_modules` | list | `["auto"]` | layers that get adapters: [auto] (attention and MLP projections found from the model) or names such as q_proj, v_proj |
| `include_experts` | bool | false | mixture-of-experts models: also put adapters on the expert layers |
| `freeze_router` | bool | true | mixture-of-experts models: keep the router frozen |
| `modules_to_save` | list | `[]` | layers trained in full next to the adapter (for example embed_tokens, lm_head) |
| `encoders` | list | `[]` | Multimodal models: encoders that also get adapters, e.g. [vision] (default []: language model only). |

### moe

| Key | Type | Default | What it does |
|---|---|---|---|
| `aux_loss_weight` | float | `0.01` | weight of the load-balancing loss that keeps the experts evenly used |
| `router_z_loss_weight` | float | `0.001` | weight of the router z-loss (keeps router logits small) |
| `freeze_router` | bool | true | keep the router frozen in full fine-tuning |
| `log_expert_utilization` | bool | true | log how many tokens each expert receives |
| `log_every_n_steps` | int | `10` | steps between expert-use logs |
| `router_dtype` | str | `auto` | float32: routers compute their logits in fp32, so near-tied expert choices are not decided by bf16 rounding. auto: the model's own precision. Router buffers saved in fp32 (such as a correction bias) always keep fp32 |

### training

| Key | Type | Default | What it does |
|---|---|---|---|
| `batch_size` | int | `2` | rows per GPU per micro-step |
| `grad_accum` | int | `4` | micro-steps added up before each optimizer step |
| `lr` | float | `0.0002` | peak learning rate (AdamW) |
| `weight_decay` | float | `0.01` | AdamW weight decay |
| `max_steps` | int | `1000` | optimizer steps to train; the run stops here even inside an epoch |
| `num_epochs` | int | `1` | passes over the training data (max_steps stops it earlier) |
| `warmup_steps` | int | `100` | steps of linear learning-rate warmup |
| `max_grad_norm` | float | `1.0` | gradients are clipped to this norm |
| `seed` | int | `42` | random seed (data order, adapter init, dropout) |
| `deterministic` | bool | false | deterministic CUDA kernels: repeatable runs, slower |
| `grad_clip` | float | `1.0` | Phase 1: used by no_sync loop |
| `max_grad_skip_steps` | int | `100` | steps in a row with a non-finite gradient (skipped) before the run stops with an error |
| `startup_timeout_s` | int | `3600` | Seconds a worker may take from start to its first completed forward+backward (dist init, model load/wrap, first batch). |
| `eval_steps` | int | `0` | eval_steps=0 disables periodic eval entirely (default — no behavior change for existing configs). Requires data.val_tokenized_path to be set; a value here with no val cache configured is a no-op. |
| `eval_batch_size` | int | `0` | 0 -> reuse training batch_size |
| `eval_max_rows` | int | `0` | cap on validation rows per eval, all ranks together (0 = whole set) |
| `target_eval_loss` | float | – | stop once eval_loss <= this |

### training.optimizer

Leave it out for fused AdamW with betas (0.9, 0.95), as before.

| Key | Type | Default | What it does |
|---|---|---|---|
| `backend` | str | `default` | default: fused AdamW. torch: any torch.optim class. plugin: an optimizer registered by name |
| `name` | str | – | plugin optimizer: muon, ademamix, adan, lion, galore, or one from a module listed in `plugins.optimizers` |
| `class_name` | str | – | torch.optim class for backend torch, e.g. RAdam |
| `kwargs` | dict | `{}` | passed to the optimizer, e.g. `betas: [0.9, 0.99]`, `eps`, `weight_decay`, `lr`. Works with every backend |

Example, Muon for the hidden matrices and AdamW for the rest:

```yaml
training:
  optimizer:
    backend: plugin
    name: muon
```

### plugins

| Key | Type | Default | What it does |
|---|---|---|---|
| `optimizers` | list | `[]` | Python modules imported before the optimizer is built; each registers optimizers with `bhaskera.trainer.optimizer_registry.register_optimizer` |

### training.distributed

| Key | Type | Default | What it does |
|---|---|---|---|
| `strategy` | str | `fsdp` | how the GPUs share the work: ddp, fsdp (FSDP2; HSDP with fsdp.sharding_strategy: HYBRID_SHARD) or pipeline |
| `expert_parallel` | int | `1` | Expert parallelism (strategy: ddp, mixture-of-experts text and multimodal models, LoRA with frozen experts): the experts of every MoE layer are shared out over groups of this many GPUs, so each GPU holds 1/N of them. 1 = off. Must divide the GPUs of the job. |
| `context_parallel` | int | `1` | Context parallelism (strategy: ddp or fsdp, so DDP, QLoRA, FSDP2, HSDP and with expert parallelism; not pipeline; text models, dense or mixture-of-experts; needs model.attn_impl: sdpa, no data.runtime_packing and BHASKERA_EXPERIMENTAL=1): one sequence is cut into this many pieces over a group of GPUs, so sequences N times longer fit. 1 = off. Must divide the GPUs of the job. See distributed/context_parallel.py. |

### training.distributed.fsdp

| Key | Type | Default | What it does |
|---|---|---|---|
| `sharding_strategy` | str | `FULL_SHARD` | FULL_SHARD (weights split over every GPU) or HYBRID_SHARD (HSDP: split within a group, see hsdp_shard_size) |
| `transformer_layer_cls` | list | `[]` | not used: the blocks to shard are found from the model |
| `param_dtype` | str | `bfloat16` | dtype of the gathered weights in forward and backward |
| `reduce_dtype` | str | `bfloat16` | dtype of the gradient reduce (auto: float32 for mixture-of-experts models, else param_dtype) |
| `buffer_dtype` | str | `bfloat16` | dtype of the model outputs and buffers (auto: param_dtype) |
| `activation_checkpointing` | bool | true | recompute each block's activations in backward instead of keeping them (less memory, about 30% more compute) |
| `cpu_offload` | bool | false | keep the weight shards in CPU memory (much slower; for models that do not fit otherwise) |
| `shard_experts_individually` | bool | true | mixture-of-experts models: each expert is its own shard unit |
| `shard_encoder_blocks` | bool | true | Multimodal models: every encoder block (vision, audio) is its own shard unit, so the tower is gathered one block at a time instead of all at once with the root. |
| `checkpoint_encoders` | bool | false | Activation checkpointing for encoder blocks too (the towers are small; usually off). |
| `root_reshard_after_forward` | bool | false | Root params are needed again at the very start of backward, so resharding them right after forward just to re-gather microseconds later is wasted communication — default False. |
| `forward_prefetch` | bool | false | Explicit next/previous-layer prefetch hints for a per-layer-wrapped transformer stack (see _apply_prefetch_hints in distributed/fsdp.py). |
| `backward_prefetch` | bool | false | prefetch the previous layer's weights in backward (see forward_prefetch) |
| `prefetch_depth` | int | `1` | How many layers ahead each layer prefetches (1 = next layer only). Deeper lets a slow all-gather start earlier, at the cost of more gathered layers resident at once. |
| `sharded_load` | bool | true | Each rank reads its own slice of every weight straight from the checkpoint's safetensors files instead of rank 0 reading everything and broadcasting it (distributed/fsdp.py). Falls back to the broadcast for anything not in the files. |
| `reshard_after_forward_group` | int | `0` | Backward all-gather cost (distributed/fsdp.py, Step 2). 0 = off (default, old behaviour). reshard_after_forward_group=K keeps a 1/K weight shard after forward so backward gathers inside blocks of K ranks; K must divide the world size. |
| `keep_gathered_layers` | int | `0` | keep the last N layers gathered between forward and backward (0: off) |
| `hsdp_shard_size` | int | `0` | GPUs per shard group. |

### training.distributed.ddp

| Key | Type | Default | What it does |
|---|---|---|---|
| `find_unused_parameters` | bool | false | allow parameters that get no gradient in a step (slower; needed by some models) |
| `gradient_as_bucket_view` | bool | true | gradients share memory with DDP's buckets (saves one gradient copy) |
| `broadcast_buffers` | bool | false | copy buffers from rank 0 to every GPU at each forward |
| `activation_checkpointing` | bool | false | Activation checkpointing under DDP. |
| `static_graph` | bool | false | DDP static_graph optimisation. When True, DDP caches the autograd reduction order from iteration 1 and reuses it, enabling extra bucketing optimisations. |

### training.distributed.pipeline

| Key | Type | Default | What it does |
|---|---|---|---|
| `stages` | int | `4` | GPUs per pipeline copy; the layers are split over them |
| `microbatches` | int | `16` | micro-batches per step per pipeline copy |
| `schedule` | str | `1f1b` | "1f1b" \| "gpipe" |
| `activation_checkpointing` | bool | true | recompute activations in backward (less memory) |
| `eval_micro_batches` | int | `16` | per pipeline copy, per periodic eval (bounds eval time) |
| `moe_experts` | str | `auto` | frozen-expert compute: auto \| loop \| bmm \| hf (HF's per-expert loop) |

### checkpoint

| Key | Type | Default | What it does |
|---|---|---|---|
| `enabled` | bool | true | save checkpoints |
| `save_dir` | str | `./checkpoints` | checkpoint folder (the run's name is added as a sub-folder) |
| `save_interval` | int | `1` | epochs between checkpoints (the pipeline strategy goes by `save_every_steps` only) |
| `save_every_steps` | int | `500` | also save every N steps, so a failed job loses at most that much (0: only at the end of an epoch) |
| `keep_last_n` | int | `2` | keep the newest N checkpoints (0: all); raise it to be able to roll back further |
| `resume_step` | int | `0` | resume from this step instead of the latest checkpoint (0: the latest) |
| `resume_skip_data` | bool | true | when resuming, skip the training data that earlier steps already used |
| `export_hf` | bool | false | when training ends, write a Hugging Face model folder: LoRA merged into the base model, or the full fine-tune over it. Runs on the CPU after the GPUs are released; a failure does not fail the run |
| `export_hf_dir` | str | – | where to write it (default: <save_dir>/hf_final) |

### logging

| Key | Type | Default | What it does |
|---|---|---|---|
| `tracker` | text-or-list | – | str \| list[str] \| None — see _normalize_trackers in loggers/__init__ |
| `project` | str | `bhaskera` | project name; the MLflow experiment unless mlflow_experiment is set |
| `run_name` | str | `run` | the run's name in MLflow and on the page |
| `mlflow_tracking_uri` | str | – | MLflow store (default file://$HOME/mlflow-runs) |
| `log_gpu_every_n_steps` | int | `10` | steps between GPU readings in MLflow |
| `mlflow_metrics` | str | `essential` | Which curves MLflow gets: essential (default), detailed or full; see utils/loggers/mlflow_metrics.py. |
| `mlflow_experiment` | str | – | experiment name; default: project |
| `mlflow_log_all_ranks` | bool | false | also log from ranks other than 0 (one curve set per node) |
| `mlflow_log_artifacts_every` | int | `50` | steps between uploads of training.log |
| `mlflow_log_adapter` | bool | false | Export the trained LoRA adapter in the standard PEFT format when training ends, keep it with the MLflow run, and (mlflow_register_model) register it as a version of that model in the MLflow model registry. |
| `mlflow_tracing` | bool | false | Record evaluations, checkpoints and epochs as traces in MLflow (the Traces tab). Off by default. |
| `mlflow_eval_report` | bool | true | Store the evaluation history and a summary with the run, and (mlflow_eval_samples > 0) that many teacher-forced example predictions at each evaluation. |
| `mlflow_eval_samples` | int | `0` | example predictions stored at each evaluation (0: none) |
| `mlflow_register_model` | str | – | register the exported adapter under this model name (needs mlflow_log_adapter) |
| `tags` | list | `[]` | labels added to the run (sweeps add sweep:<name> and trial:<n>) |
| `group` | str | – | a label that groups runs (a sweep, a series of tries) |

### inference

| Key | Type | Default | What it does |
|---|---|---|---|
| `max_new_tokens` | int | `512` | longest answer, in tokens |
| `temperature` | float | `1.0` | sampling temperature (higher: more varied answers) |
| `top_p` | float | `0.9` | nucleus sampling: keep the smallest set of tokens whose probability adds up to this |
| `top_k` | int | `50` | sample only among the k likeliest tokens |
| `do_sample` | bool | true | sample; false gives greedy answers |
| `batch_size` | int | `1` | prompts answered together |
| `kv_cache` | str | `static` | static, turboquant (compressed, see inference.turboquant) or none |
| `device` | str | `auto` | auto (a GPU when there is one), cuda or cpu |
| `torch_compile` | bool | false | compile the model with torch.compile (slow start, faster answers) |

### inference.turboquant

| Key | Type | Default | What it does |
|---|---|---|---|
| `enabled` | bool | false | compress the KV cache with TurboQuant |
| `key_bits` | int | `4` | bits per key value |
| `value_bits` | int | `2` | bits per value entry |
| `residual_window` | int | `128` | newest tokens kept uncompressed |
| `protected_layers` | int | `2` | first and last layers kept uncompressed |

### inference.speculative

| Key | Type | Default | What it does |
|---|---|---|---|
| `enabled` | bool | false | speculative decoding with a small draft model |
| `draft_model_name` | str | `` | folder of the draft model (same tokenizer as the main model) |
| `num_draft_tokens` | int | `5` | tokens the draft model proposes per step |

### monitoring

| Key | Type | Default | What it does |
|---|---|---|---|
| `dashboard` | bool | true | start the Ray Dashboard with the job |
| `dashboard_host` | str | `127.0.0.1` | the Ray Dashboard can submit jobs: not on all interfaces by default |
| `dashboard_port` | int | `8265` | Ray Dashboard port on the head node |
| `metrics_export_port` | int | `8080` | port where Ray exports Prometheus metrics |

### monitoring.metrics

| Key | Type | Default | What it does |
|---|---|---|---|
| `enabled` | bool | true | log the per-step system and speed metrics |
| `system_every_n_steps` | int | `10` | steps between CPU and GPU readings |
| `cuda_every_n_steps` | int | `10` | steps between CUDA memory readings |
| `gpu` | bool | true | log GPU use, memory, power and temperature |
| `cpu` | bool | true | log CPU and host memory use |
| `cuda_memory` | bool | true | log CUDA allocated and reserved memory |
| `throughput` | bool | true | log tokens per second and MFU |
| `peak_tflops_per_gpu` | float | `312.0` | the GPU's peak bf16 TFLOPS, used for MFU (312 for A100) |
| `throughput_window` | int | `50` | steps averaged for the speed numbers |
| `throughput_warmup` | int | `5` | first steps left out of the speed numbers |
| `step_timing` | bool | true | Per-step data/compute/optimizer breakdown (trainer/step_timing.py) and, every straggler_every_n_steps, a cross-rank all-gather naming the slowest rank and host. 0 disables the straggler check. |
| `straggler_every_n_steps` | int | `10` | steps between checks naming the slowest GPU and host (0: off) |
| `node_stats_every_n_steps` | int | `10` | GPU and host readings of every node, gathered to rank 0 (utils/node_stats.py); 0 disables it. Per-node curves are logged only while the job has at most node_stats_per_node_max nodes. |
| `node_stats_per_node_max` | int | `16` | per-node curves only up to this many nodes |

## Environment variables

Set these before `./submit.sh`, `bhaskera-dashboard` or a job script (`export NAME=value`, or `NAME=value ./submit.sh ...`).

| Variable | What it does |
|---|---|
| `SLURM_ACCOUNT` | The Slurm account jobs are charged to. Unset: your login name if it is one of your accounts, else your default account |
| `DRY_RUN=1` | `submit.sh` runs every check and prints the sbatch line, but submits nothing |
| `SKIP_PREFLIGHT=1` | `submit.sh` skips the recipe check (`bhaskera-preflight`) |
| `BHASKERA_SHM_CLEAN=0` | jobs do not free the `/dev/shm` files they leave on their nodes |
| `BHASKERA_BAD_NODE_HOURS` | how long a faulty node is kept away from (default 24) |
| `BHASKERA_JOB_HISTORY_DAYS` | how many days of ended jobs the dashboard lists (default: all that Slurm keeps) |
| `SKIP_QOS_CHECK=1` | `submit.sh` skips the check of your partition limits |
| `SERVE_HOURS` | Hours a chat server runs (default 2) |
| `EVAL_HOURS` | Hours a benchmark job may take (default 2) |
| `JUDGE_HOURS` | Hours a judge or code-test job may take (default 2) |
| `BHASKERA_EXCLUDE` | Nodes to keep jobs off, comma separated (added to the nodes earlier jobs found faulty) |
| `BHASKERA_AUTO_RESTART=0` | Turn off the automatic restart after a node fault |
| `BHASKERA_MAX_RESTARTS` | How many times in a row a job may restart itself after node faults (default 2) |
| `BHASKERA_NODECHECK=0` | Skip the check of every node before training starts |
| `BHASKERA_EXPERIMENTAL=1` | Allow features that are still experimental (context parallelism) |
| `BHASKERA_STRICT_CONFIG=1` | A recipe key that does nothing is an error instead of a warning |
| `BHASKERA_NO_FETCH=1` | Do not download the models and datasets a recipe names; only say what would be downloaded |
| `BHASKERA_CPU_PARTITION` | Partition for CPU jobs (`./submit.sh tool ...`, Tokenization); default: the cluster's default partition |
| `BHASKERA_CLUSTER_PROFILE` | A cluster profile file (default `.bhaskera/cluster.yaml` in your run folder, else the one shipped for the cluster) |
| `BHASKERA_PARTITION`, `BHASKERA_MAX_HOURS`, `BHASKERA_GPUS_PER_NODE`, `BHASKERA_CPUS_PER_NODE`, `BHASKERA_MEM_PER_NODE`, `BHASKERA_NET_INTERFACE` | The same facts as a cluster profile, for a cluster that has none |
| `BHASKERA_DOWNLOAD_HOSTS` | Login nodes with internet, comma separated, when the cluster profile does not list them (downloads, and the node the dashboard runs on) |
| `BHASKERA_WORKDIR` | Your run folder (the folder with `submit.sh`); default: the current folder |
| `BHASKERA_RUNS` | Run folder the dashboard makes from the shared kit when you start it elsewhere (default `~/bhaskera-runs`) |
| `BHASKERA_RECIPES` | Extra folder of recipes the dashboard lists |
| `BHASKERA_MODELS`, `BHASKERA_DATA` | Shared model and data folders the dashboard suggests in path boxes |
| `BHASKERA_TASKS_DIR` | Folder of your own benchmark tests (default `tasks` next to `submit.sh`) |
| `BHASKERA_BAD_NODES` | File where faulty nodes are remembered |
| `BHASKERA_HUB_LAUNCH=0` | Turn off starting jobs from the dashboard (it then only shows them) |
| `BHASKERA_MLFLOW_IDLE_MIN` | Minutes without a visit after which the dashboard's MLflow stops (default 20); the next visit starts it again |
| `BHASKERA_TIMING_LOG` | A file where the dashboard writes one line per request (time, address, status, milliseconds) and per start-up step, for finding lags; every answer also carries a Server-Timing header |
| `BHASKERA_DOCS_URL` | Address of this manual, for the dashboard's Docs menu |
| `BHASKERA_VLLM_HOME`, `BHASKERA_VLLM_PYTHON`, `BHASKERA_VLLM_ARGS` | Where vLLM is installed (default `$BHASKERA_HOME/vllm`), the Python to use, extra arguments for the vLLM server |
| `BHASKERA_CODETEST_ISOLATION=required` | Refuse to run model-written code unless the node can isolate it |
| `BHASKERA_BACKEND=hf` | `bhaskera-infer`: use plain transformers instead of the built-in engine |
| `BHASKERA_RAY_HARD_EXIT=0` | Ray Serve chat servers exit normally instead of at once on `scancel` |
| `BHASKERA_PROFILE_OOM=1` | On an out-of-memory error, write a CUDA memory snapshot that shows where the memory went |
| `BHASKERA_NSYS=1`, `BHASKERA_NSYS_START_STEP`, `BHASKERA_NSYS_STOP_STEP`, `BHASKERA_NSYS_FLUSH_SECONDS` | Nsight Systems capture of a few steps (default steps 12 to 14), for profiling |
| `BHASKERA_OBSERVABILITY` | Folder of Prometheus and Grafana for the GPU charts (default `$BHASKERA_HOME/observability`) |
| `BHASKERA_PYTHON` | Python used by `install-vllm.sh` (default the ExaAI venv) |
| `BHASKERA_VENV`, `BHASKERA_CUDA` | Install scripts: the venv folder and the CUDA version of PyTorch to install |

Set by ExaAI itself, listed so you recognise them: BHASKERA_DIR, BHASKERA_HOME, BHASKERA_KIT, BHASKERA_MODULE, BHASKERA_QUICKSTART, BHASKERA_VERSION (set by `module load bhaskera`); BHASKERA_LOGIN_HOST, BHASKERA_LOGIN_PORT (the login address the module saves for the tunnel command); BHASKERA_HOPPED, BHASKERA_HUB_TOKEN, BHASKERA_EXTERNAL_PREFIX (the dashboard, between its own steps and behind a web portal); BHASKERA_RESUME_OF, BHASKERA_RESUME_STEP (set by `submit.sh resume`); BHASKERA_RESTARTS, BHASKERA_RESTART_CHAIN (the automatic restart, counting its restarts); BHASKERA_CACHE, BHASKERA_STATE_DIR, BHASKERA_CP_IMPL (internal paths and a test switch).

