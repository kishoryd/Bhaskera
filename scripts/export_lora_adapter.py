"""
Export the LoRA adapter from a Bhaskera training checkpoint as a standard PEFT adapter.

The code lives in bhaskera.launcher.export; this file keeps the old command working:

  python scripts/export_lora_adapter.py --checkpoint <save_dir>/step_0000030 --config <training yaml> --out <adapter dir>
  (--checkpoint may also be a save_dir: the highest completed step is used)

To get a whole Hugging Face model folder (adapter merged into the base model), see
  python -m bhaskera.launcher.export merge --help
"""
import sys

from bhaskera.launcher.export import main

if __name__ == "__main__":
    sys.exit(main(["adapter", *sys.argv[1:]]))
