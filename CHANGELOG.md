# Changelog

All notable changes to Bhaskera are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/): **MAJOR** for config or API changes that break existing
runs, **MINOR** for new features that keep existing configs working, **PATCH** for fixes only.

## [1.0.0] - 2026-12-21 update

ExaAI now runs on transformers 5 as well as 4.57. The same code passes the full test suite on both (4.57: 1156 passed; 5.25: 1155 passed, 3 skipped that only apply to 4.x). Tested on PARAM Rudra A100s with torch 2.8.0 (CUDA 12.8), transformers 5.25.1, peft 0.22, accelerate 1.16, datasets 5.2, liger-kernel 0.8.7 and flash-attn 2.8.3. Same recipe and data on both versions, 2 GPUs:

| Run | transformers 4.57 | transformers 5.25 |
|---|---|---|
| Qwen3-14B LoRA, DDP | 5.1 s/step, 32.2 GiB | 4.9 s/step, 32.1 GiB |
| Qwen3-14B LoRA, FSDP | 10.25 s/step, 21.3 GiB | 10.1 s/step, 21.3 GiB |
| Qwen3-30B-A3B LoRA, DDP | 8.7 s/step, 60.4 GiB | 2.4 s/step, 59.9 GiB |
| Qwen3-30B-A3B LoRA, FSDP | 23.9 s/step, 35.9 GiB | 20.9 s/step, 34.8 GiB |
| Qwen3-VL-8B LoRA, DDP | 1.72 s/step, 20.6 GiB | 1.72 s/step, 20.6 GiB |

Losses agree step for step (MoE aux loss too); resuming gives the same numbers on both.

torch 2.9 works too (suite: 1162 passed), but it is not faster than 2.8 on A100 for these runs, so 1.0.0 stays on 2.8. One catch: with the cuDNN that ships with the torch 2.9 wheel (9.10), the bf16 Conv3d patch embedding of Qwen3-VL drops to a slow kernel (47 s/step instead of 1.7). ExaAI now runs that layer as a plain matmul when it sees torch 2.9 or newer with cuDNN older than 9.15; the result is the same and the step time is back to 1.72 s. Set `BHASKERA_CONV3D_AS_LINEAR=0` or `1` to force it off or on.

- **MoE models use transformers 5's stacked experts.** All experts of a layer are one tensor and run together, which is why Qwen3-30B-A3B trains 3.6 times faster under DDP. Routing is still pinned between forward and recompute, expert parallelism shards the stacked tensors, FSDP reads each rank's experts straight from the checkpoint files, and LoRA stays off the experts unless `lora.include_experts` is set. Exported models keep the usual one-tensor-per-expert layout, so vLLM and older transformers read them.
- **Hub kernels stay off.** transformers 5 swaps in kernels downloaded from the Hugging Face Hub when the `kernels` package is installed; compute nodes have no internet and the numbers would change. Set `USE_HUB_KERNELS=YES` to allow them.
- **Loading needs more host memory on transformers 5.** The experts are restacked while loading. DDP ranks now load straight onto their GPU; under FSDP, rank 0 holds the converted model in host RAM (about 60 GB for Qwen3-30B-A3B), well inside the 170 GB per node that `submit.sh` asks for.
- **Older custom-code models keep loading** (`trust_remote_code`): helpers removed in transformers 5 are put back and legacy class flags are honoured.
- **Qwen3-VL on transformers 5** gets the `mm_token_type_ids` it now needs, from the image and video token ids, so existing tokenized caches keep working.
- On A100, transformers' grouped expert kernel needs torch 2.9 or newer; with torch 2.8 it uses a loop with one host sync per layer, which is what the table shows. Moving to torch 2.9+ needs a flash-attn build, as there are no official wheels past torch 2.8.

### Installation

- **The installer builds the tested stack.** `setup.sh` now pins PyTorch 2.8.0 (with matching torchvision and torchaudio) instead of taking the newest, uses the CUDA 12.8 build on every CUDA 12 machine, and installs the prebuilt flash-attention 2.8.3 wheel, compiling only when it does not fit. `install-bhaskera.sh` names CUDA 12.8 and the same wheel, and `requirements-paramrudra.lock` holds the versions every 1.0.0 benchmark ran with (transformers 5.25.1, peft 0.22, accelerate 1.16, bitsandbytes 0.51, liger-kernel 0.8.7, Ray 2.56.1). `BHASKERA_TORCH` picks another PyTorch at your own risk.
- **Setups without Slurm, modules or a shared install are documented**: one machine, several machines joined with Ray, a personal copy on a Slurm cluster, and a shared install without Lmod.

### More than one GPU type

A cluster profile can now list several GPU types (`gpu_types`), each with its partition, GPUs per node, memory, NVLink, peak TFLOPS and Slurm gres. A one-type profile works as before.

- **Pick the GPU first.** Create recipe starts with the GPU when the cluster has more than one. The recommendation is made for that GPU (memory, GPUs per node, NVLink, network) and the recipe records it as `resources.gpu`; choosing the recipe in Train selects the same GPU and partition. `submit.sh --gpu NAME` does the same from the command line.
- **FSDP loads models larger than host memory.** Under transformers 5, FSDP rank 0 held the whole model in host RAM while loading, and Qwen3-235B-A22B (470 GB) was killed on a 187 GB node. When the checkpoint is larger than 75% of the host memory the job may still use (free memory capped by the job's memory cgroup, since a node can report far more free memory than Slurm lets the job take), rank 0 now builds an empty model like the other ranks, every rank reads its own shard from the files, and rank 0 supplies only buffers and the new LoRA weights. `BHASKERA_RANK0_META=1` or `0` forces it on or off.
- **QLoRA on MoE models says what it saves.** Under transformers 5 the experts of Qwen3-MoE and similar models are stacked tensors, which bitsandbytes does not quantize: Qwen3-30B-A3B QLoRA peaked at 59 GiB per GPU, as plain LoRA does. Loading now warns how many GiB of expert weights stay in bf16.
- **A wrong quantization value is refused.** `model.quantization` used to accept anything and quietly train in full precision for any value other than `qlora`, so `4bit` loaded Llama-70B in bf16 and ran out of GPU memory. It now takes `none` or `qlora` (`4bit` and `nf4` mean `qlora`) and stops with a clear message otherwise.
- **Advice follows the hardware.** On NVLink nodes FSDP inside a node replaces Pipeline when the model fits one node, with HSDP across nodes. On H100 with NVLink, Qwen3-14B LoRA ran FSDP as fast as DDP (1.95 s vs 2.03 s a step on 4 GPUs) with 14 GiB per GPU instead of 32; on the A100 PCIe pair FSDP was twice as slow. Serving advice warns when tensor parallel would run over PCIe.
- **MFU uses the GPU the job runs on** (training and vision loops), not a fixed A100 figure.
- **The node check stops a job early** when torch has no kernels for the GPU, when the job landed on another GPU type than it asked for, or when its nodes have different GPUs.
- **H100 fixes.** With torch 2.8, transformers sends MoE experts to `torch._grouped_mm` on Hopper, which takes only bf16; other dtypes now use transformers' fallback. The local Ray cluster counts the CPUs the job may use, not the whole node, so workers no longer hit the per-user process limit.
- **Arm (GH200).** `setup.sh` picks the cu129 torch index on aarch64, the only one with torch 2.8 for Arm.
- **Checkpoints record the hardware** (world size, micro-batch, gradient accumulation, GPU, torch). A resume on another number of GPUs skips the same samples, not the same per-rank batch count, and says when the global batch or the GPU changed.
- **No more guessed GPU counts.** `train.sbatch` and `serve.sbatch` take the count Slurm gave the job and stop with a message when there is none, instead of assuming 2. A partition with different nodes shows the smallest GPU count and every GPU type.
- **Pipeline works on transformers 5.** It built the rotary embedding with a `device` argument that transformers 5 removed, so every pipeline run stopped at start-up; and for MoE models it looked up the stacked expert tensors in checkpoints that store one expert at a time. The stage loader now joins the per-expert weights the way transformers does (gate before up). Found by a 1-node run of every benchmark cell before the scaling runs.
- **Tested** on PARAM Rudra A100 (1193 passed) and Grace H100 (1190 passed); on H100, Qwen3-30B-A3B LoRA FSDP on 2 GPUs ran 2.17 s a step against 21.0 on the A100 PCIe pair, DDP 1.35 against 2.46.

## [1.0.0] - 2026-12-01 first release

There is one version number, 1.0.0, and the shared install on PARAM Rudra is updated in place. This section lists everything that changed since the first build of 2026-11-23, newest first.

### The latest changes

- **Dashboard: easier to read, nothing dropped.** Text is 1 px larger everywhere and the grey text has more contrast in both themes. The Jobs page lists every ended job Slurm still knows (it was the last 30 days, at most 200); set `BHASKERA_JOB_HISTORY_DAYS` for a limit. The account menu is redesigned (no sideways scroll, the run folder copies with one click), the search box is smaller, the free-GPU button shows a small bar with the free count, and its table has a Reserved column.
- **The dashboard no longer leaves MLflow running on the login node.** The page's MLflow ran in its own session and was stopped only when the page closed cleanly, so a page that was killed or lost its SSH connection left MLflow and its workers running for weeks. MLflow now runs under a small watcher (`bhaskera.launcher.childwatch`) that stops it and every worker when the page is gone, a new page stops the servers that earlier pages of yours on that node left behind, and MLflow runs one worker instead of four.
- **Dashboard.** Copy buttons, and Verify on a dataset that checks out, show a tick; Delete files on a model is hold to confirm; the message after submitting is shorter; a running job's panel shows one time line (time used of the limit); the Jobs table shows the step bar for training and the stage in words otherwise.
- **Run folders keep up with the module from the command line too.** `./submit.sh` now brings its folder's job scripts up to the installed ExaAI before each run (`python -m bhaskera.paths refresh`) and starts again if `submit.sh` itself changed; a copy that differs is kept as `<name>.before-<date>`. Run folders made before this replace their old `submit.sh` on their next run and the rest on the run after. Opening the dashboard did this already.
- **Training jobs show their stage.** The Jobs table and the job panel show where a training job is: Queued, Setting up (with what it is doing, such as connecting the GPUs or loading the model), Training (with the step meter) or Finishing. When the node check stops a job, the Timeline now says which node and why. Also fixed: the magnetic hover now applies to every page's header buttons, including Add dataset.
- **A Timeline for every job.** The job panel's Timeline tab shows where the time went (queue, setting up, training, wrap-up) and each stage with its time: submitted, nodes given, the node check, Ray, each start-up step of the trainer, the first step, every evaluation and checkpoint, and the end. The longest stage is marked. Training jobs write the stages to `logs/timeline_<job id>.tsv` (`BHASKERA_TIMELINE`); older jobs show Slurm's times only.
- **The page shows its evidence and its commands.** A failed job's panel lists what `bhaskera-diagnose` found, each with the log line it rests on; a click shows the lines around it. Check first and every job started from the page show the `./submit.sh` line behind them, with Copy. Also fixed: the job panel no longer leaves a gap on the right of wide screens, and the top search box shows a text cursor.
- **Shared memory is freed when a job ends.** Killed jobs (cancelled, failed, out of time) used to leave files in `/dev/shm` that held a node's memory until the staff cleared them; the node check then stopped the next job there. Each node's part of a training, evaluation or serving job now runs through `bhaskera.launcher.shmclean`, which removes your files made during the job once nothing uses them, however the job ends. Nothing is removed while another job of yours runs on the same node. `BHASKERA_SHM_CLEAN=0` turns it off. Tested on PARAM Rudra after a normal end and after `scancel`.
- **`bhaskera-diagnose` says how a job ended.** Finished, cancelled, stopped by the node check, or failed and why, each with the log line and its number. When no known cause matches it shows the first real error. `--json` gives the same for scripts.
- **`bhaskera-diag` measures properly and exits cleanly.** Warm-up calls, 20 timed all-reduces of 256 MB, bus bandwidth (as nccl-tests reports it) and the nodes used. A worker no longer aborts after PASSED. On PARAM Rudra NCCL uses InfiniBand between nodes (8.5 to 9 GB/s bus bandwidth on the 100 Gb/s port).
- **Preflight is quicker and quieter.** The tokenizer check reads `tokenizer.json` without loading transformers (Check first: about 4 s instead of 35 s). Tokenized data made from a moved copy of the same model no longer warns.
- **Dashboard.** Settings in the account menu (dark theme, Home charts, job-end alerts, menus on hover, less motion, forget saved filters); a sun and moon theme switch; failures that were run again count as resolved; the bell can be cleared item by item, all at once or by swiping; hold to confirm also on Cancel job and Stop endpoint; a tick when a job is submitted; a Metrics tab with charts for every node; loading placeholders while a page or dialog opens; filters remembered per page; 30 days of ended jobs.

- **MLflow's run lists open fast on a large store.** The MLflow the dashboard starts keeps every run it has read and reads a run's files again only when they change, so a run list no longer re-reads every metric file of every run. Set `BHASKERA_MLFLOW_CACHE=0` for plain MLflow.
- **A faulty node is used again after 24 hours.** It was three days. Set `BHASKERA_BAD_NODE_HOURS` for another limit.
- **The dashboard opens on the folder you work in.** `submit.sh` remembers its folder, and the dashboard uses it when it is started
  from anywhere else: another folder, the home folder after the move to a login node with internet, or the one-line command from a
  laptop (which now also passes the folder). `bhaskera-dashboard ray --workdir <folder>` opens a page on any run folder, so separate
  setups can run side by side; an empty or new folder gets a copy of the kit. The page shows the folder in its footer, and the user menu
  lists the recent ones with the command that opens a second page on one. The page uses the MLflow store of its run folder. New users
  on a cluster whose profile sets `runs_folder` (PARAM Rudra: the scratch twin of the home folder) get their first run folder there;
  anyone who already has `~/bhaskera-runs` keeps it.

- **The end of a multi-node log shows on the page.** After training, Ray prints shutdown messages from every node (1.6 MB on a 32-node
  multimodal run), which hid the loss and step from the dashboard. The job script now leaves them out, and the page hides them in older logs.

- **Hugging Face access on its own.** The user menu's Hugging Face access opens only the key, not the download form. In the download
  dialog a gated repository now says whether your key already has access; if not, it links to the repository's page to accept its terms
  or request access (Hugging Face lets only the account itself do that) and offers Check again.

- **Chat fixes.** "Open the chat" on an endpoint's card opens that endpoint's chat (it pointed nowhere), the page opened at an address
  like `#/serve` shows that page, and Chat playground opens the running chat instead of the start form. With no endpoint running, the
  Serve page says so and offers to start one. Compare with… is always there and can start any of your trained runs or the shared base
  models; the new endpoint joins the comparison when loaded. The checkpoint choice of Serve is under More options.

- **Validation data follows the training data in Create recipe.** Picking a model changed the training data to that model's but left the
  validation data on the first one in the list, often made for another model. It now takes the `_val` twin of the training data, else
  data of the same model family and length, and none rather than another model's; a validation set you pick yourself is kept.

- **Liger kernels work on compute nodes without C headers.** Triton compiles a small C module with gcc when a GPU kernel first runs, and
  PARAM Rudra's compute-node image has no `/usr/include`, so every job with `use_liger_kernel: true` (the dashboard's default) stopped
  with `stdlib.h: No such file or directory`. The install now keeps a copy of the login node's C headers (`slurm/install-c-headers.sh`,
  also run by the central update), and every job uses it on a node that has no headers of its own and the same C library version
  (`scripts/job_env.sh`, read by `bhaskera-activate.sh`). The node check compiles a two-line C file when the recipe uses Liger and stops
  the job at once, with what to do, if that fails; it does not mark the nodes as faulty for it. The failure report names this cause.
- **A job that fails while loading the model is listed under Runs.** The MLflow run is opened before the model is loaded, so a failure
  during loading is recorded as a FAILED run with its log, not lost.
- **Ended jobs on the page.** Jobs that ended in the last 24 hours are listed under Jobs with how they ended, why a failed one failed
  (the node check's verdict or the failure report from its log), and its log.
- **The node check says why a node is short of memory.** When files that other users' jobs left in `/dev/shm` hold the memory, it says
  how much and whose, so the cluster staff can remove them.

- **Standard names.** Shipped recipes are named `<model>-<method>-<parallelism>.yaml` (`qwen3-14b-fsdp.yaml` is now `qwen3-14b-lora-fsdp.yaml`,
  `qwen3-14b-qlora.yaml` is `qwen3-14b-qlora-ddp.yaml`, `tokenize-hf-name.yaml` is `tokenize-hf-dataset.yaml`); the central update removes the
  old shipped files. Slurm jobs are named `bhaskera-<task>-<name>` (`bhaskera-train-qwen3-14b-lora-fsdp`, `bhaskera-serve-<model>`), and so
  are their log files; job cards show the name without the prefix. The page uses common terms: Endpoint and Stop endpoint, Register model,
  Model registry, Hyperparameter sweep, Resume training, Chat playground, LLM-as-a-judge, Data cleaning, Glossary, Cluster status. Short
  names in the page's code (`L`, `DL`, `mcol`, `fx` and others) have descriptive names.

- **Live numbers on a chat server's card.** While a model is served, its card shows the requests answered and in progress, the time to the first
  token, the average response time, tokens per second and errors, counted by the chat server since it started. With Ray Serve it also shows how
  many copies of the model are running, starting or failed. The numbers come with the server's health check, so they work with every engine.
- **The Ray Dashboard is opened from a job's card only.** The Monitor menu and page no longer list its sections (Overview, Jobs, Nodes, Workers,
  Metrics, Logs, Serve, GPU charts), which only worked while a job ran; the Ray Dashboard card on the home page is gone too.
- **Ready-made recipes you can train at once.** Train from a recipe also lists the shipped recipes whose model is among the shared models and
  whose data is among the shared tokenised data; ExaAI fills in the paths (checkpoints go to your run folder) and saves the filled copy as
  `recipes/<name>-shared.yaml`. The separate Custom recipe entry is gone from the Train menu.
- **Serve and Benchmark take a shared base model.** Both forms ask whether to use a model you trained or a shared base model (the cluster's
  shared models and your downloads); a new user, with nothing trained yet, starts on the shared list. A benchmark of a base model is kept as its
  own MLflow run. **The Registry menu is shorter**: Saved models, Download a model and Export under Models; Datasets, Download a dataset and Clean
  under Data. Save a model is a button on the Registry page, Tokenization is in Train, and Hugging Face access is in your account menu.
- **Prepare data is now called Tokenization** on the page. **Path suggestions open in the page's own list** under the box (arrow keys, Enter,
  Escape), instead of the browser's popup, which on some systems opened dark, full height and beside the dialog.
- **Allocation ring on the home page.** Your account's allocation as a ring, used and free, with the hours left. It reads Slurm's own limit
  (`sshare`: `GrpTRESMins` against `GrpTRESRaw`, GPU hours first), or a site command set as `credits_command` in the cluster profile. Without a
  limit it shows the hours used. `python -m bhaskera.launcher.credits` prints the same numbers.
- **Estimated time under every job.** A running training job shows when it should finish, how long is left and the total; a waiting job shows
  Slurm's start estimate and its time limit; a job that has not logged a step yet shows when its time limit ends. A finish estimate past the time
  limit says so. **A GPU button in the top bar** lists, per partition, the GPUs and nodes free now, busy and down (from `sinfo`, new `GET /api/gpus`). **The log window shows where the log is stored on the cluster** (and the error log, when separate), with a Copy path button.
- **Prepare data is in the Train menu and on the Train page**, as step 1, instead of only inside Create recipe. When a Prepare data job ends, the page fetches the list of tokenised data again at once and says so, so the new data is in the training data list without reopening the page.
- **Serve a saved checkpoint, not only the final model.** The Serve form has a Checkpoint list (the final model or any saved step); on the command line, `./submit.sh serve --run <id> --checkpoint <step>`. The step is turned into a LoRA adapter on the node once and reused, and the chat window names it (`<run>-step<N>`).
- **Compare with… in chat.** With more than one chat server running, each question can go to up to three other servers at once; the answers stand in columns, each headed with its model, adapter or checkpoint and job. Any mix of checkpoints, sizes and families.
- **The judge compares any two models.** `--a-url` / `--b-url` (and `--a-name` / `--b-name` for the report) replace `--tuned-url` / `--base-url`, which still work; the report says "model A" and "model B" instead of tuned and base.
- **Fixed: a multimodal recipe started from the command line did not get the dashboard's settings.** What the YAML leaves out (what the data holds, picture size, frame and audio limits, sequence length) now comes from the prepared data's `metadata.json`, and multimodal runs get Liger off and 8 media workers by default, as the dashboard writes them. Anything in the YAML still wins.
- **The config check before Start is faster** (22 s to a few seconds): the tokenizer is read from `tokenizer.json` without loading transformers, a passed kernel check is remembered until the packages change, and the data-cache check no longer loads Ray. While a job is checked and handed to Slurm a message with a running clock stays on screen until the job number or the reason it failed appears.
- **The laptop command for the dashboard is one `ssh`.** It used to go to a fixed login node with internet in two hops, through a socket file. The page now starts on whichever login node you land on, so the tunnel and the page are on the same machine: `ssh -p 4422 -t -L 8265:localhost:<port> <user>@<cluster> "bash -lc 'module load bhaskera/1.0.0 && bhaskera-dashboard ray --hub-port <port>'"`. Downloads still work from a node without internet (they run on a `download_hosts` node), and `--node` still pins a node.
- **Every option has a help line.** 121 command options had no description in `--help`; each has one now, and every recipe setting has a one-line description (shown in the dashboard's All settings box). The Command Reference (`docs/cli.md`, and on the docs site) lists all of them, with every recipe setting and environment variable.
- **The training log prints the MLflow run id** (`=== MLflow run id: ... ===`), so chat, benchmark, register and resume can be used from the terminal without opening MLflow.
- **Privacy between users of a login node.** MLflow (which has no login), the forwarded Ray Dashboards of your jobs, your chat servers and the middle hop of the laptop tunnel listened on ports that every user of the login node could open. They are now socket files in `~/.bhaskera/sockets` (only you can open that folder); the page reaches them for you. Checked with two real users on one node.
- **Image classifiers.** `model.kind: image_classifier` (or `vit`) fine-tunes ViT, DeiT, BEiT, DINOv2 and similar models on labelled pictures (a JSONL file or a folder per class), with DDP, FSDP2, HSDP and LoRA. ViT-Base reaches 89.6 % on Food-101 in 600 steps.
- **`evaluate media`.** Scores a model that reads pictures, video or audio on held-out examples next to its base model: exact match, relaxed accuracy, ANLS, token F1 and word error rate, stored in MLflow.
- **vLLM serves pictures, video and audio** (Qwen3-VL with vLLM 0.11, Qwen2.5-Omni); an answer the engine cuts off is now an error instead of an empty answer; `install-vllm.sh` adds the audio extras.
- **Monitor lists every part of MLflow and of the job's Ray Dashboard** (experiments, registry, compare runs, loss curves, GPU and memory, run files; overview, jobs, nodes, workers, metrics, logs, serve, GPU charts), one entry each.
- **Tokenizer check on the page:** the largest token id comes from the Parquet footer, without reading the data, and it is read in a separate process so the page stays responsive.
- **Fixed: Prepare data from the page said it had failed** although its job was queued (it did not recognise sbatch's own message), so a second click queued it twice.
- **Fixed: a cancelled run could not be resumed at once.** Its MLflow run still said RUNNING; a run whose job has left the queue now counts as stopped.
- **Docs:** a Command Reference with every command and option, generated from the commands' own help.

- **Fixed: judge and code-test jobs ended with exit code 1.** They wrote their report correctly, then crashed while saving the scores in MLflow, because `judge.sbatch` gave MLflow the registered name (`my-model@champion`) when it needs the run id. It now finds the run id first. Found by running the job for real on the cluster; the shared install ran both modes (pairwise judging with Qwen3-14B, and code tests) and the fixed job exits with 0.

- **One shared version.** On PARAM Rudra the shared install is a single version, `bhaskera/1.0.0`, and it now runs the latest code. New releases reach it with `scripts/update_central.sh <tag>`, which switches the code, job scripts, recipes and modulefile in place and keeps a backup; the name users type does not change. `scripts/deploy_central.sh` still builds a separate version for a release that needs different packages.
- **Slurm account lookup.** Some users got "invalid account" on their first job, because ExaAI took your login name as your Slurm account. It now asks Slurm: your login name if it is one of your accounts, otherwise your default account. You can still choose one with `export SLURM_ACCOUNT=<account>`, and when Slurm refuses a job for its account the message lists the accounts you have.
- **Dashboard ports no longer collide.** Two people on the same login node could not both start MLflow (it always used port 5000), and two user ids 10,000 apart got the same port. Each user now gets a port of their own, and if it is busy the next free one is taken and remembered, so the tunnel command stays the same from run to run.
- **The tunnel lands on a login node with internet.** The command printed for your laptop now goes to a login node that has internet (one of `download_hosts` in the cluster profile, chosen by your user id), instead of whichever node the login address hands out. If you start the dashboard on a node without internet, it moves you to one that has it; `--stay` turns that off.
- **The same command in every shell.** A shell that never loaded the module (inside `screen` or `tmux`, for example) used to print a different command with the name of the login node. The address the module gives is now saved the first time, and a shell that still does not know it says so and how to fix it.
- **Fixed:** `./submit.sh tool ...` jobs asked for four hours, more than the default partition allows, and waited forever. They now ask for one hour.
- **Tidier multi-node chat script.** `serve.sbatch` is rewritten in named steps with comments; it does the same as before.
- **Adding a feature is easier.** `docs/new-feature-checklist.md` lists everything a feature has to reach, `test_integration.py` fails when a feature is missing from the install script or the dashboard, and `scripts/deploy_central.sh <version>` builds a released version for everybody in one command.
- **Docs.** The README, the launcher README and this file are brought up to date and rewritten in plainer language.

### Chat engines, export, restart, parallelism, cleaning, judge, sweeps and the Tools tab
This release adds chat on three engines, export, advice on a setup, automatic restart, two new kinds of parallelism, data cleaning, a judge for your models, sweeps and a Tools tab on the dashboard. Everything was run on PARAM Rudra before the release; `RELEASE_TESTING.md` says what was run for each feature and what is still open. The full test suite passed on an A100 node (766 tests).

#### New
- **Chat on Ray Serve, vLLM or SGLang, on one node or several.** `./submit.sh serve --run <run> --engine ray|vllm|sglang|auto`. Ray Serve is the default: one copy of the model per GPU, several answers at once, and images, video and audio still work. vLLM and SGLang are faster for many users or very long conversations and can split a model too big for one node over several nodes (text only; install them once with `install-vllm.sh` and `install-sglang.sh`). `--engine auto` picks one from the model size, the conversation length and the number of users. Measured on Qwen3-14B with 16 users asking at once: vLLM answered all of them in 2.4 seconds, Ray Serve in 47. Qwen2.5-72B ran on vLLM split over 2 nodes.
- **Export to a Hugging Face folder.** `python -m bhaskera.launcher.export merge --run <run or name@alias> --out <folder>` adds the trained adapter into the base model, one weight file at a time, so it needs memory for one file and not the whole model. A 72B model took 7.5 minutes and about 2 GB. `export full` does the same for a full fine-tuning checkpoint.
- **Advice on a setup.** `./submit.sh recommend <model>` suggests the method, parallelism, number of nodes and a recipe to start from, with an estimate of the training time when you give the amount of data.
- **Automatic restart after a node fault.** When a job stops because of a GPU, network or node failure, it puts itself back in the queue away from that node and continues from its last checkpoint, at most twice. Out-of-memory and mistakes in the recipe are not restarted. `BHASKERA_AUTO_RESTART=0` turns it off, and the Train dialog has a switch.
- **Expert parallelism** (`training.distributed.expert_parallel: N`) for mixture-of-experts models trained with LoRA and DDP. Each GPU of a group keeps 1/N of the experts. On Qwen3-30B-A3B (one node, two A100s): 34.6 GB per GPU instead of 61.6 GB, a step in about 5 seconds instead of 11, and the same loss.
- **Context parallelism** (`training.distributed.context_parallel: N`), experimental: it cuts a very long sequence over several GPUs. On Qwen3-14B with 8,192 tokens it used 41 GB per GPU instead of 55 GB but was about four times slower, so use it only when a sequence does not fit otherwise. Set `BHASKERA_EXPERIMENTAL=1` to use it.
- **Cleaning tools for every file type.** `data_tools` reads JSONL, JSON, CSV, TSV, Parquet, Arrow, plain text and `.gz` files, and has `clean` (repairs text, drops unreadable, empty, duplicate and too short or long rows), `convert`, `inspect`, `dedupe`, `filter` and `split`. `--mask-pii` hides e-mail addresses, phone numbers, card, Aadhaar and social security numbers, IP addresses (both kinds), passwords and keys. Tested on a 3.2 GB JSONL file and a 1.5 GB Parquet file.
- **A judge for your models.** `./submit.sh judge` starts a stronger model next to yours and has it compare your tuned answers with the base model's (in both orders, with a check for position bias), or score each answer from 1 to 10, or run the programs your model writes against small tests. Code tests run in a sandbox with no network and no access to your files.
- **Sweeps on the dashboard.** Start, then Sweep: pick a recipe, list the options and their values, and ExaAI queues one job per trial within your queue limits and ranks the results.
- **A Tools tab on the dashboard** (Start, then Tools) for recommend, export, clean and judge, and a card for each on the Train, Serve and Evaluate pages. Starting a job answers at once; the page no longer waits for the login node.
- **More multimodal data layouts:** `llava`, `caption`, `vqa`, `transcription`, `openai` and the existing `chatml`, from JSONL, CSV, TSV or Parquet.
- **Release tools.** `scripts/release.py check|prepare|bundle` checks that the version, the modulefile and this file agree, cuts the changelog section and builds a tarball with its checksum.
- **The preflight check** now also refuses, on the login node, a combination that cannot work (expert or context parallelism with the wrong strategy or QLoRA, a Pipeline whose stages do not divide the GPUs), instead of the job failing after it waited in the queue.
- **On the home page,** the GPU charts (Grafana) are inside the MLflow card, and the Ray Dashboard is its own card.

#### Fixed
- Qwen2.5-Omni kept writing after the end of its answer and made up the user's next question. Chat now stops at every end-of-turn marker the tokenizer knows.
- vLLM did not start across nodes: Ray's security token, the readiness check and the missing C headers on compute nodes are handled. Checked on 5 nodes.
- SGLang needs C++ headers and a CUDA toolkit with `nvcc` on the compute nodes: the toolkit is named in the cluster profile (`cuda_home`). A node count that does not divide the model's attention heads is refused before the job starts.
- `./submit.sh serve --engine auto` failed from the command line, and a missing engine was only found after the job had started. Both are fixed.
- A LoRA adapter trained for a different base model is refused before any engine starts, with both sizes in the message. vLLM used to answer with nonsense and SGLang crashed.
- Ray Serve stops cleanly on `scancel` and no longer ends with "Aborted (core dumped)".
- A sweep with no cluster profile queued everything on the default (CPU) partition without checking your limits. It now refuses and says what to set.
- Data cleaning: a phone number at the end of a sentence was not masked; card numbers swallowed the space after them and ISBNs were masked; Parquet files needed four times their size in memory (now read in pieces); a JSON array is read item by item.
- A data folder with a stray `.txt` next to structured files is refused the same way by training and by the cleaning tools; a README or LICENSE is ignored.
- The full test suite hung in the expert-parallel test. PyTorch cannot fork a process that has already used autograd, so each worker is now a fresh process.

#### Changed
- The product is called ExaAI, powered by Bhaskera, with a new logo. Commands, the module name, environment variables and the Python package keep the name `bhaskera`.
- Shipped recipes keep the adapter (`logging.mlflow_log_adapter: true`), so Chat, Benchmark and Register work for runs made from them. The starter configs are in the kit. Copying the kit into an existing folder now works.
- Many more data formats for the tokenizer (`prompt_completion`, `dolly`, `qa`, `scored_response`, `tool_calling`, plain text) and for tokenising straight from Hugging Face names; downloads run on a login node with internet; datasets have names and versions; full fine-tuning is available in Create recipe; checkpoints can go to a folder you choose, with a disk-space check before anything large is written; the run table, the Downloads dialog, sign-in to Hugging Face, GPU energy per run, log out, and a calmer Home page. The details of each are in the guide.
- Recipes for every model and method that fitted in the benchmark (21 recipes), and a cluster profile that knows the GPU memory.
- Your files (MLflow runs, small settings, the benchmark data cache) now stay in your run folder.

### The first build (2026-11-23)
The first release. Bhaskera fine-tunes language models, and models that also read images, video and audio, on Slurm GPU
clusters with Ray.

#### Training
- LoRA, QLoRA (4-bit frozen base) and full fine-tuning, from one YAML file. Strategies: DDP, QLoRA + DDP, Pipeline (1F1B / GPipe),
  FSDP2 and HSDP. `target_modules: [auto]` finds the LoRA layers of any architecture; MoE models get frozen routers, a
  load-balancing loss and a router z-loss.
- **Multimodal:** images, video and audio next to text (Qwen3-VL, Qwen2.5-Omni thinker) with the same strategies. Encoders are found
  from the model config, each encoder block is its own FSDP unit and encoders are frozen by default; every rank runs every encoder,
  so FSDP never waits on a batch without a given modality. Media are loaded while training and never stored in the tokenised cache.
- Chat data in `chatml`, `alpaca` or `sharegpt` form (or your own), tokenised once into a Parquet cache; runtime sequence packing
  removes padding.
- Sharded checkpoints with the newest N kept, saved every `checkpoint.save_every_steps` steps (default 500) and when the run ends. A run
  that stopped is continued with `./submit.sh resume --run <id>` or the **Resume** button: the same recipe, nodes and time, the optimizer and
  learning-rate schedule at the saved step, and the training data already used skipped. `--step N` goes back to an earlier checkpoint (the
  later ones are set aside, not deleted), and the resumed run is tagged `resumed_from`.
- Recipe checks before queueing (`bhaskera-preflight`): model files, libraries, data, GPU-memory fit, and any option that does nothing.
- A node check before every job and a plain-words failure summary after it; faulty nodes are remembered and avoided.
- Hyperparameter sweeps (`python -m bhaskera.launcher.sweep`) and data tools (`inspect`, `dedupe`, `filter`, `split`).

#### Home page and results
- `bhaskera-dashboard ray`: one web page with your jobs (state, progress, live loss, MFU and GPU load per node), a log window, links to
  the Ray Dashboard, GPU charts and MLflow, and your recent runs.
- Cancel a job, or close a chat server, from the page (two clicks; only your own Bhaskera jobs).
- Start a training job, a chat server or a benchmark from the page. *Check first* runs the limits and preflight without submitting.
- Chat with a tuned model, the base model, or both side by side, from the same weights (`./submit.sh serve`).
- Benchmark a tuned model against its base with the lm-evaluation-harness (`./submit.sh eval`); results are stored with the run.
  Your own tests: `evaluate init-task` turns a question/answer JSONL file into a test, `--save-samples` keeps every example's answer,
  and `evaluate review` shows what tuning fixed, broke and left wrong, with a file of examples to correct.
- MLflow: about 20 curated curves by default, the trained adapter in standard PEFT format, evaluation report and traces.
- Model registry: `register add` (or the **Register a model** card) saves a trained run's adapter under a name and version with its base
  model and results as tags, and an alias such as `champion`; `register list` and `resolve` find it again, and `serve` and `eval` accept
  `name`, `name:3` or `name@alias` wherever a run id goes.

#### Clusters
- Nothing is tied to one site: partitions, GPUs and CPUs per node, host memory and the network interface come from a cluster profile
  (`slurm/clusters/`). PARAM Rudra ships as one profile. Without a profile, `submit.sh` uses `$BHASKERA_PARTITION` and the hours you give.
- Slurm QoS limits are read from the cluster and checked before submitting.
- A shared install (`slurm/install-bhaskera.sh`, Lmod modulefile) and a quick-start kit of models, tokenised data and recipes.

#### Security
- The home page and everything behind it are private to your user, the MLflow page and Ray Dashboard listen on the local machine only,
  and the Ray Dashboard is read-only through the home page. See [SECURITY.md](SECURITY.md).

#### Configs
- `configs/` has the option reference, one starter per parallelism for text and for multimodal, and a tokenizer config for each
  model type. Tested recipes for the supported models are in `slurm/recipes/`.

[Unreleased]: https://github.com/kishoryd/Bhaskera/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/kishoryd/Bhaskera/releases/tag/v1.0.0
