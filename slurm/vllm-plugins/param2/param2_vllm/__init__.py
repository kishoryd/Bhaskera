"""vLLM plugin for Param2.

vLLM 0.36 dropped its own Param2 model and runs Param2 through the transformers backend, which loads the
model's remote code; that code imports a transformers function that no longer exists, so the server stops.
This puts back the Param2 model code of vLLM 0.35 (param2moe.py, Apache-2.0), which needs no remote code.
"""


def register():
    """Called by vLLM at start-up: serve Param2MoEForCausalLM with the code in this package."""
    from vllm import ModelRegistry
    ModelRegistry.register_model("Param2MoEForCausalLM", "param2_vllm.param2moe:Param2MoEForCausalLM")
