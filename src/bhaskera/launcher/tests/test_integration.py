"""A new feature must be wired in everywhere, or this fails and says where it is missing.

When you add a feature, the code is only part of it. It also has to reach:

  * the central install (install-bhaskera.sh copies the job scripts),
  * submit.sh (the command a user types) and, if it starts a job, the dashboard (launch.py and hub_ui.py),
  * the preflight, if a bad setting can be caught before the job waits in the queue,
  * the modulefile help, RELEASE_TESTING.md and the CHANGELOG.

docs/new-feature-checklist.md walks through all of it. These tests check the parts that can be checked by a machine.
"""
from __future__ import annotations

import re
from pathlib import Path

from bhaskera.launcher import launch

ROOT = Path(__file__).resolve().parents[4]
SLURM = ROOT / "slurm"
UI = (ROOT / "src/bhaskera/launcher/hub_ui.py").read_text()
SUBMIT = (SLURM / "submit.sh").read_text()
INSTALL = (SLURM / "install-bhaskera.sh").read_text()

# Kinds of start that have no choice of their own in the Start dialog, because the page offers them elsewhere (a button on a card, a link).
NO_START_CHOICE = {"cancel": "the Cancel button of a job card", "tokenize": "Prepare my data, under Create recipe",
                   "evaltask": "Add a test of your own, inside Benchmark", "tool": "the Tools choice (kind 'tools' in the page)",
                   "restart": "the Restart button of a failed training job's panel"}


def test_every_job_script_is_copied_by_the_central_install():
    for script in sorted(SLURM.glob("*.sbatch")):
        assert f'"$KIT"/{script.name}' in INSTALL, f"{script.name} is not copied by install-bhaskera.sh: users of the central install would not have it"


def test_every_helper_script_a_job_runs_is_copied_too():
    for name in ("submit.sh", "make-quickstart.py", "install-vllm.sh", "install-sglang.sh"):
        assert f'"$KIT"/{name}' in INSTALL, f"{name} is not copied by install-bhaskera.sh"


def test_every_job_script_is_started_by_submit_sh():
    for script in sorted(SLURM.glob("*.sbatch")):
        stem = script.stem
        assert re.search(rf'(\b{stem}\.sbatch|"\$what\.sbatch"|tool\.sbatch)', SUBMIT) or stem in SUBMIT, f"submit.sh never starts {script.name}"


def test_every_kind_of_start_has_a_place_in_the_dashboard():
    for kind in launch.KINDS:
        if kind in NO_START_CHOICE:
            continue
        assert f'data-k="{kind}"' in UI, f"launch.KINDS has '{kind}' but the Start dialog has no choice for it (add it, or list it in NO_START_CHOICE with where it lives)"


def test_every_tool_has_a_button_in_the_dashboard():
    for tool in launch.TOOLS:
        assert f'data-tool="{tool}"' in UI, f"launch.TOOLS has '{tool}' but the Tools tab has no button for it"


def test_every_tool_is_handled_by_the_backend():
    source = (ROOT / "src/bhaskera/launcher/launch.py").read_text()
    for tool in launch.TOOLS:
        assert f'tool == "{tool}"' in source, f"launch._tool does not handle '{tool}'"


def test_the_commands_in_the_submit_header_exist():
    header = SUBMIT.split("set -euo pipefail")[0]
    for word in re.findall(r"#   \./submit\.sh (\w+)", header):
        assert f'"${{1:-}}" == "{word}"' in SUBMIT or f'== "{word}" ||' in SUBMIT or f'"{word}")' in SUBMIT, f"submit.sh documents '{word}' but does not handle it"


def test_every_cluster_profile_setting_is_documented_in_the_example():
    from bhaskera.launcher import cluster_profile
    example = (SLURM / "clusters" / "example.yaml").read_text()
    for key in ("name", "gpus_per_node", "gpu_mem_gb", "peak_tflops", "cuda_home", "partitions"):
        assert key in example, f"the example cluster profile does not show '{key}'"
        assert hasattr(cluster_profile.ClusterProfile(), key), f"ClusterProfile has no '{key}'"


def test_version_modulefile_and_changelog_agree():
    """The parts of scripts/release.py check that do not depend on the state of the git tree."""
    import subprocess
    import sys
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "release.py"), "--root", str(ROOT), "check"], capture_output=True, text=True)
    for line in done.stdout.splitlines():
        if any(word in line for word in ("version ", "module file", "CHANGELOG")):
            assert not line.startswith("[error"), line          # a warning (for example about the Unreleased section) is fine
