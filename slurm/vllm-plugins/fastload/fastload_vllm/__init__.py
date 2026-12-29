"""vLLM plugin: load safetensors checkpoints with plain whole-file reads, several files at once (see reader.py).

vLLM calls register() in every process at start-up. It swaps the safetensors reader that vLLM's default loader uses
for reader.iterate. vLLM's own reader is still used when BHASKERA_FAST_LOAD=0, when a load strategy other than the
default was chosen (--safetensors-load-strategy prefetch or torchao), and for expert parallelism, where vLLM skips
other ranks' experts before reading.
"""
import logging

from . import reader

logger = logging.getLogger("fastload_vllm")
OWN_STRATEGIES = (None, "lazy", "eager")     # strategies this reader replaces; the others keep vLLM's reader


def uses_own_reader(strategy, local_expert_ids, shuffle=False) -> bool:
    """True when this load should go through vLLM's own reader instead of this one."""
    return not reader.enabled() or strategy not in OWN_STRATEGIES or bool(local_expert_ids) or bool(shuffle)


def make_iterator(original):
    """A drop-in for vLLM's safetensors_weights_iterator that reads through reader.iterate."""
    def safetensors_weights_iterator(hf_weights_files, use_tqdm_on_load, safetensors_load_strategy=None,
                                     local_expert_ids=None, **options):
        shuffle = options.get("shuffle_safetensors_files")
        if uses_own_reader(safetensors_load_strategy, local_expert_ids, shuffle):
            yield from original(hf_weights_files, use_tqdm_on_load, safetensors_load_strategy,
                                local_expert_ids, **options)
            return
        yield from reader.iterate(list(hf_weights_files), report=logger.warning)
    safetensors_weights_iterator.original = original
    return safetensors_weights_iterator


def register():
    """Called by vLLM at start-up in each process: use the fast reader in vLLM's default loader."""
    try:
        from vllm.model_executor.model_loader import default_loader
    except ImportError as e:
        logger.warning(f"fast load: vLLM's default loader was not found ({e}); vLLM's own reader is used")
        return
    current = default_loader.safetensors_weights_iterator
    if getattr(current, "original", None) is None:
        default_loader.safetensors_weights_iterator = make_iterator(current)
