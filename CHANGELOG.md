# Changelog

What changed for people who use ExaAI.

## [1.0.0]

### Next

**Fixes**
- Home page: the Training activity and Eval loss charts and the Charts switch (also in the account menu) are gone.
- Data page: a cleaned, split or tokenized dataset sits under the one it was made from, in a tree that opens with a
  chevron; each says how it was made (split shares and seed, model and length)
  under a short name (full name on hover); uploads say so in Source.
- Data and Models pages: an upload shows as a row with its progress, as a download does; Download buttons save a dataset
  version or a model folder to your computer; Add dataset has "Add tokenized data"; the split choice is a switch, and
  validation and test from other folders sit behind their own switch; shorter empty-list texts.
- vLLM can put copies of a model on several nodes behind one address: `--copies-over-nodes` with `--nodes`, or "A copy
  on every node, one address" in the serve form. vLLM places the copies over the job's Ray cluster.
- Sarvam-105B serves on vLLM 0.36: its rope, named "deepseek_yarn" in the checkpoint, is passed to vLLM as "yarn", the name
  transformers' DeepSeek-V3 code knows (it stopped with KeyError 'deepseek_yarn'). 8-bit on one node: ready in 6.5 min.
- Long documents in chat: the chat window attaches text files (txt, md, csv, json, code, logs) and shows about how many
  tokens each is; the chat server's text limit follows the model's context length instead of 20,000 characters; a max
  context length longer than the model was trained for turns on YaRN (at most 4 times, for example Qwen3-14B at 128k).
- vLLM loads models about three times faster from a parallel file system: a vLLM plugin reads the checkpoint files
  whole, several at once (Qwen4-35B-A3B: weights in 59 s instead of 156 to 211 s). `BHASKERA_FAST_LOAD=0` turns it off.
- Registered and downloaded data no longer disappears from the page when the first job started from it creates the
  run folder's settings folder: what `~/.bhaskera` holds is brought in at that moment, not only when the dashboard starts.
- Tokenised data now shows in the data list: a finished tokenize job registers its cache as
  <source>-<model>-<sequence length>. Before, it only printed the cache path.
- The Data page shows clean, split and tokenize jobs at the top while they wait or run, and says when one finishes
  whether its data is in the list.

### 2026-12-27

First release of ExaAI, built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera).

**Training**
- LoRA, QLoRA and full fine-tuning of language and multimodal models on Slurm GPU clusters, from one YAML recipe.
- DDP, FSDP2, HSDP, Pipeline and expert parallelism, run from 8 to 128 nodes with models from 14B to 235B parameters.
  Context parallelism for very long sequences is included behind `BHASKERA_EXPERIMENTAL=1`.
- Ready recipes for Qwen3, Llama-3.3, Mistral-Large, BharatGen Param and Sarvam models.
- One run can train on several datasets, each with its own share of the rows (`data.mix`).
- A check before the job is queued refuses recipes that cannot fit in memory or whose data was prepared for another
  tokenizer.
- Resume from the last checkpoint or an earlier one. A job stopped by a faulty node requeues itself without that node.
- Jobs can run in a Slurm reservation.

**Evaluation**
- Benchmarks of a tuned model against its base model, including Indian-language tests, your own question-and-answer
  tests and a judge model.

**Serving**
- Chat with a model through vLLM, Ray Serve or Transformers, on one node or several.
- Share a model with other people through a gateway, each with their own API key and limits. Programs use it like the
  OpenAI chat API.
- A Monitoring page for shared models, and more or fewer copies of a model as traffic changes.
- vLLM options for 8-bit weights, speculative decoding and a cache in CPU memory.

**Dashboard**
- A web dashboard to start training, inference and benchmarks, follow jobs, download models and data, prepare data,
  chat, open MLflow and manage API access. One command on your laptop opens it.

**Data**
- Tools to inspect, clean, convert, deduplicate, filter and split data, and to mask personal data.

**Project**
- Released under the Apache 2.0 license.
