# Changelog

What changed for people who use ExaAI. The release of 27 December 2026 is v1.0.0; the dated sections before it were test builds of 1.0.0. The next release is v1.0.1.

## [1.0.0]

### Next

**Changes and fixes**
- The dashboard uses about 400 MB less memory on the login node. MLflow now runs as one process instead of two. It starts the first time you open it and stops after 20 minutes without use (`BHASKERA_MLFLOW_IDLE_MIN`); the next visit starts it again.
- The dashboard's page server uses about 40 MB instead of 150 MB. It reads the model registry straight from MLflow's files instead of loading MLflow, which also makes the model lists on the Start forms quicker to fill. Removing runs or model versions now takes a few seconds, because a short-lived helper process makes those changes.
- The dashboard no longer freezes for about 10 seconds every half minute on accounts with a long Slurm history. It reads the full list of ended jobs once, in the background, and after that asks Slurm only for jobs that ended since it last looked. Overlapping refreshes now share one lookup instead of each asking Slurm again.
- Timing for finding lags: every answer from the dashboard says how long it took (Server-Timing, shown in the browser's network panel), the page refresh names its slow parts, and `BHASKERA_TIMING_LOG=<file>` writes one line per request and per start-up step.
- MLflow opens about twice as fast from the dashboard: about 5 seconds after the first click instead of 10 to 15 on a busy login node. MLflow is now loaded once instead of twice when it starts, and the page notices sooner that it is ready.

### 2026-12-27

**Changes and fixes**
- Jobs can run in a Slurm reservation: `./submit.sh --reservation <name> ...` (or `BHASKERA_RESERVATION`) and a Reservation field on the Start forms for training, inference and benchmarks.
- Monitoring shows time per token (TPOT), 99th percentiles, people asking and a live 15-minute view (`bhaskera-gateway monitor --period live --watch 10`); shared models get more or fewer copies on other nodes, by hand or by themselves with traffic (Copies on the Inference and API access pages, `bhaskera-gateway scale`).
- The Monitoring page stays quick when many people have it open: everybody who asks for the same view within 5 seconds gets the same answer, and only one of them works it out.
- Each dashboard uses about 500 MB less memory on the login node: the page server no longer loads PyTorch and transformers, which it never used.
- Expert parallelism works for MoE models bigger than a node's memory (Qwen3-235B-A22B, Mixtral-8x22B): every GPU reads only its own experts and the shared layers from the checkpoint files, instead of each loading the whole model on the CPU first. FSDP's sharded load now reads Mixtral checkpoints as well.
- Expert parallelism trains the right model: DDP no longer copies rank 0's experts over every other GPU's own experts when it starts (the run trained, but with loss 4.9 instead of 0.7 on Qwen3-30B-A3B).
- Expert parallelism no longer crashes with Liger on: Liger's fused MoE kernel stopped with a CUDA illegal memory access on each GPU's share of the experts, so it stays off when expert parallelism is on (Liger's other kernels are kept).
- Context parallelism works with mixture-of-experts models (the router balance loss is computed over the whole sequence) and with every method but Pipeline: QLoRA + DDP, FSDP2, HSDP and expert parallelism.
- Expert parallelism reads the checkpoint the same way for multimodal MoE models (Qwen3-VL-30B-A3B and the larger Qwen3-VL MoE models), which before ran out of host memory with EP 2 and 4. Their experts are stored with two axes swapped, and the sharded load now turns them round as it reads them, as transformers does. Blocks of stacked experts are read with plain file reads rather than through the memory map, which on a Lustre file system takes one GPU's share of Qwen3-VL-30B from over 40 minutes to about 2.
- Path boxes on the dashboard suggest the shared models and data again when they sit next to the ExaAI install (/home/apps/bhaskera/models and data): only the install folders themselves are left out.
- Job logs show the ExaAI version for every user of a shared install. Before, git refused a folder owned by someone else and the log said "unknown".
- Training finds a dataset's pictures again when they sit two folders below the moved data folder (images/vqav2/0001.jpg). The shared multimodal-bench data, moved into data/multimodal, failed on every picture row with file not found.
- Multimodal data in another layout (LLaVA conversations, question and answer, caption) without data.format now gets an error that names the format to set, not only the missing messages column.

- LoRA on Nemotron-H and other models with Mamba layers: the automatic targets leave out the Mamba out_proj and
  conv1d, which PEFT refuses, so training no longer stops while the adapters are set up.
- Param2 still starts on vLLM 0.36, which runs it through the transformers backend and stops on Param2's own code:
  install-vllm.sh adds a small vLLM plugin with the Param2 model code of vLLM 0.35 (slurm/vllm-plugins/param2).
- Qwen4 can be served with vLLM 0.36: tool calls and thinking use vLLM's qwen4 parsers, since Qwen4 has no chat
  template to read them from, and the Start inference form asks for Trust remote code, which its tokenizer needs.
- Restart of a training job now really starts over. Before, it continued from the newest checkpoint, so restarting a
  finished run trained nothing. The old checkpoints are moved to a folder next to them, not deleted.
- The memory check before training counts gradients and optimizer state for full fine-tuning, so a job that cannot fit
  is refused before it waits in the queue. Multimodal models are sized from their language part, so jobs that fit are
  no longer refused.
- Your own question-and-answer tests score answers in Hindi and every other script. Before, only a-z and 0-9 were
  compared, so these answers always scored 0. The answer must now appear as whole words (4 no longer matches 14). Tests
  made earlier keep the old scoring until they are made again.
- Benchmark results on the page: a base model benchmarked on its own shows its scores instead of "Not tested".
  Perplexity and bits per byte show the plain number, and lower counts as better. A change is green or red only when
  it is bigger than the noise of the test; otherwise it stays grey.
- A download that fails stays in the Models or Datasets table with the reason, and can be tried again or dismissed.
  Before, it disappeared after a short message. Continuing a stopped download needs disk room only for the part still
  missing.
- Starting a chat server or a benchmark says the real time limit. When the chosen hours are more than the partition
  allows for that many nodes, the form and the job's start message say so. A chat server still waiting in the queue is
  shown as waiting, not as "No endpoint is running".
- Chat: a long conversation goes on past 25 questions; the oldest turns are left out instead of the question being
  refused. An answer cut at the length limit says so, through API keys too (`finish_reason: length`). The longest answer
  is 1024 tokens by default, and 2048 can be chosen.
- API keys: a request over the person's limit of requests at the same time waits in line, for up to a minute, until one
  of theirs finishes. Before, it was refused at once, so programs sending many requests in parallel failed.
- Start inference suggests vLLM for every text model that fits one node, not only for long conversations or many users:
  it answers faster even for one person. Ray Serve is still suggested for pictures, video and sound, and when vLLM is
  not installed. `./submit.sh serve` without `--engine` still uses Ray Serve.
- vLLM on one node runs a copy of the model on every GPU of the node unless you choose fewer, as Ray Serve already did.
  Before, a shared model left the second GPU of a node idle.
- vLLM fits the context length to the GPU memory when none is chosen (`--max-model-len auto`, vLLM 0.12 and newer).
  Before, a model whose own limit is longer than the memory holds did not start.
- Stop in the chat now stops the Transformers engine at once. Before, it kept writing the answer to its end and the
  next question waited for it.
- Start another model, in the chat, checks the model's size first and starts it with the engine, nodes and GPUs it
  needs, as Start inference does. A model too large for this cluster is not started.
- Start inference no longer suggests Ray Serve for a model whose type the installed transformers does not know (and
  whose folder brings no code of its own); it says why, and suggests vLLM when vLLM knows the model.
- A model repository with only GGUF files is refused when you look it up, with the name of the original repository to
  use. Before, the whole download ran first and was refused at the end.
- Downloads of a model with safetensors weights leave out other copies of the same weights (`.bin`, `.pth`,
  `original/`, GGUF). Llama-3.3-70B is 131 GB instead of 263 GB. The preview says how much is left out.
- The Models page lists the models shared on this cluster, under a Shared tab, so nobody downloads them again. You can
  give one a name and a note of your own or take it off your list; its files cannot be deleted from the page.
- A merge that stopped half way no longer blocks its folder name. Starting it again moves the unfinished folder aside
  (`NAME.unfinished-<time>`) and merges into the name you chose. A finished merge, or one still running, is never touched.
- The merge, clean and split forms show what they really use: one CPU job of at most an hour. Before, they showed the
  GPUs and partition of a training job.
- The Benchmark form offers Indian-language tests: pick a language (Hindi, Bengali, Telugu, Tamil, Kannada, Malayalam,
  Marathi, Gujarati, Punjabi, Odia, Assamese or Urdu) and tick Belebele, Global PIQA, Global MMLU or IndicParam. They
  were already installed but had to be typed by name.
- GSM8K shows the score that finds the final number wherever the answer puts it. Before, it showed the strict score,
  which needs the exact `#### 42` layout, so chat models scored near zero even when their maths was right. The saved
  examples match the score shown.
- A chat server counts only the GPUs it was handed. A judge job gives each of its two servers one GPU; before, each
  tried to start a copy on both.
- A judge too big for one GPU runs on every GPU of the node: your model answers first, then stops, then the judge
  loads. A judge too big for the whole node is refused at the start with its size and the node's memory, instead of
  failing to load after the answers.
- `bhaskera-gateway tunnel` prints the laptop command for someone with their own cluster account, including the hop to
  the gateway's login node. The API access page shows it with the node and port filled in. Before, the documented
  command assumed port 8443 on the gateway, which is wrong when the gateway took the next free port.
- The example code on the API access page uses the address that works on your laptop (`localhost:8443`). Before, it
  showed the gateway's port on the login node, which a laptop cannot reach.
- A Transformers or Ray chat server refuses OpenAI options it cannot carry out (`stop`, `seed`, `logprobs`, penalties,
  `top_k` and others) and names them, instead of ignoring them. Default values that client libraries send are accepted.
- A training run that runs out of GPU memory stops at once. Ray used to retry it twice, reloading the model each time
  only to run out again on the same step. Other worker failures keep the `--max-failures` retries.
- The "200 · quick check" on MMLU and other grouped tests asks about 200 questions in all. The limit used to apply to
  each subject, so MMLU asked 9,183.
- API usage logs older than a week are kept gzipped, so the shared folder no longer grows by a full file a day. The
  Monitoring page and `bhaskera-gateway usage` read them as before.
- vLLM servers take `--fp8` (8-bit weights made while loading: half the memory, so a 72B model fits one node) and
  `--speculative mtp` for models that ship extra prediction layers; `--speculative` alone still guesses from the
  conversation. The suggested setup now also gives the smallest 8-bit setup and whether the model can use MTP.
- The page no longer flickers: the cluster grid and the job panel are redrawn only when something changed (focus
  stays on the button you were on), a loading placeholder appears only when data takes longer than 300 ms, the
  content keeps its width whether a page scrolls or not, Home holds its height while its lists load, the GPU count
  keeps its width, and every page title sits at the same height.
- The page is consistent across pages: every dialog closes with the same × icon and has a Cancel button, the
  main button names what it does (Start training, Start benchmark, Register model, …) and says why when it is
  greyed out, Check first shows only where there is something to check, empty tables read the same everywhere,
  one spelling (tokenize), Delete for things that are deleted, and small dialogs fit their content.
- Start inference offers the speculative method (n-gram, or MTP when the model has a draft layer) and 8-bit
  weights for vLLM, and the suggested setup says when 8-bit weights need fewer GPUs.
- Sarvam-30B starts on vLLM again: its own model code cannot be compiled, so the server runs it eagerly
  (one copy on each GPU).

**Serving**

- vLLM keeps what a model thinks apart from its answer, in the chat and through API keys. Turn on Think before answering
  in the chat to see it.
- New switches for vLLM: speculative decoding (`--speculative`) and a cache in CPU memory (`--cpu-cache`).
- Many questions sent at the same moment are all answered. Before, some connections were dropped.
- A Monitoring page for shared models: speed, load, failures, warnings and the last requests, by model and by person.
  `bhaskera-gateway monitor` prints the same numbers.
- API keys are safer: every chat server has its own secret, vLLM fetches no addresses, and one person's requests can no longer
  slow down everybody else's. Start the gateway and the shared models again after the update.
- Clearer errors through API keys: a wrong model name is answered with the names a key can use, and `reasoning_effort` turns
  thinking on.
- A person who closes the connection frees the model at once, and stopping the gateway lets answers in progress finish.
- Shared models answer many people much faster: each copy of a model works on up to 128 questions at a time instead of 32,
  and people wait in the order they came. Qwen3-14B on one node gives 6,700 tokens/s with 256 people.
- The gateway takes 1,024 connections at a time instead of 512. With about 500 people it no longer runs out of open files and
  reports running models as stopped, and whoever comes on top of the limit is told so instead of being cut off.
- `keys rotate` keeps the old key's length of life.
- The thinking of Param2 and Sarvam-30B stays out of their answers, and a model that vLLM cannot run is refused before it loads.
- A model on several nodes runs in a Ray cluster that other users of the nodes cannot join.

**Dashboard**

- The Jobs page asks before it removes a job, or several, from the list.

**Data**

- Cleaning keeps the joiners that Marathi, Kannada, Malayalam and Bengali words are written with. Before, it removed them.

### 2026-12-24.2

**Serving**

- vLLM 0.35 is supported and is what `install-vllm.sh` installs. It runs newer models such as Qwen3.8 and Gemma 4, adapters
  on mixture-of-experts models, and 4-bit loading.
- When vLLM refuses a question, the chat shows its reason.

### 2026-12-24

**Training**

- Train one run on several datasets, each with its own share of the rows (`data.mix`).
- Recipes for Sarvam-1, Sarvam-M, Sarvam-30B and Sarvam-105B.
- Param2 and Sarvam mixture-of-experts models train faster: Sarvam-30B takes 10.5 seconds per step instead of 39.7.
- Models trained with full fine-tuning can be chatted with, benchmarked, exported and registered from their run.
- `recommend` suggests DDP or QLoRA for mixture-of-experts models that fit on one GPU.
- Pipeline runs save checkpoints as often as the recipe says and keep only the newest ones. Before, they saved every step
  and kept everything.
- Resuming from an earlier step works for pipeline runs, and they continue with the recipe's learning-rate schedule.

**Serving**

- Share a model with other people through a gateway, each person with their own API key and limits. Programs use it like the
  OpenAI chat API, with streaming, tool calls and structured answers. See [Sharing a model](docs/sharing.md).
- Choose the nodes, GPUs and number of servers when starting a model, and restart it automatically after a crash.
- The start form suggests an engine, nodes and GPUs for the model you pick.

**Dashboard**

- New API access page for shared models, people, keys and limits. The gateway can be started and stopped there.
- One command on your laptop opens both the dashboard and the API.
- People who share a cluster account share one dashboard.
- Evaluation and Inference have the same layout as Jobs.

**Project**

- ExaAI is released under the Apache 2.0 license.
- Running `setup.sh` again reuses the environment instead of stopping.

### 2026-12-21

First release.
