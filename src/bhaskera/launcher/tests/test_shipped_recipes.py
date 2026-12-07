"""Every recipe shipped in slurm/recipes loads with the real config loader, names no key that does nothing, and matches its file name."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
from bhaskera.config import load_config_checked  # noqa: E402

RECIPES = sorted((Path(__file__).resolve().parents[4] / "slurm" / "recipes").glob("*.yaml"))
TRAINING = [p for p in RECIPES if not p.name.startswith("tokenize")]




@pytest.mark.parametrize("path", TRAINING, ids=lambda p: p.stem)
def test_recipe_loads_cleanly(path):
    cfg, unknown = load_config_checked(str(path))
    assert unknown == [], unknown
    assert cfg.logging.run_name == path.stem

