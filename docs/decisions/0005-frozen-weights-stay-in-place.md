# 5. Keep the frozen weights where they are

## Decision

For LoRA and QLoRA, use DDP when the model fits on one GPU and pipeline parallelism when it doesn't. FSDP and HSDP are
available, but they are the last choice for these methods.

## Why

- With LoRA almost all weights are frozen. FSDP still sends all of them to every GPU twice per step, about 280 GB for a 70B
  model. With one 100 Gb/s link per node and no GPUDirect, that took about 47 seconds per step at any number of nodes.
- With pipeline parallelism each GPU keeps its own layers. Only activations move between stages, and only the small LoRA
  gradients are averaged between copies.
- Measured on nodes with 2 × A100: with pipeline, the 70B model stayed at 31% MFU (the share of the GPU's peak speed) from 8
  to 64 nodes. FSDP fell from about 34% at 8 nodes to between 7% and 27% at 32 to 64 nodes.

## What it costs

- Pipeline has its own training loop, so a new training feature has to be added in two places.
- It supports decoder models laid out like Llama and Mistral, and mixture-of-experts models such as Qwen3-MoE and Mixtral.
- On a faster network FSDP may do better. Measure again before relying on these numbers elsewhere.

See [`pipeline.py`](../../src/bhaskera/distributed/pipeline.py).
