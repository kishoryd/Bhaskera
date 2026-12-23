# 6. Sharded checkpoints to continue, standard files to use

## Decision

During training, every GPU writes its own part of a checkpoint. A finished LoRA run also saves its adapter in the standard
PEFT format.

## Why

- Writing in parts means no single GPU or node has to hold the whole model and optimiser.
- A small `.complete` file is written last. A checkpoint without it was cut short and is never used.
- Only ExaAI can read the sharded files. A PEFT adapter loads in any tool that knows Hugging Face models.

## What it costs

- There are two formats, and [`export.py`](../../src/bhaskera/launcher/export.py) to turn one into the other.
- Only the newest two checkpoints are kept unless the recipe says otherwise, so going back further has to be planned.

See [`checkpoint.py`](../../src/bhaskera/distributed/checkpoint.py) and
[`adapter_export.py`](../../src/bhaskera/utils/adapter_export.py).
