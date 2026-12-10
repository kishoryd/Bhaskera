"""A run folder's job scripts follow the shared kit, and the user's old copies are kept."""
from __future__ import annotations

from bhaskera import paths


def test_changed_scripts_are_updated_and_the_old_ones_kept(tmp_path):
    kit, run = tmp_path / "kit", tmp_path / "run"
    kit.mkdir(); run.mkdir()
    (kit / "submit.sh").write_text("new submit")
    (kit / "eval.sbatch").write_text("new eval")
    (kit / "train.sbatch").write_text("same")
    (kit / "serve.sbatch").write_text("brand new")
    (run / "submit.sh").write_text("old submit")
    (run / "eval.sbatch").write_text("my edited eval")
    (run / "train.sbatch").write_text("same")
    (run / "recipes").mkdir(); (run / "recipes" / "a.yaml").write_text("mine")
    env = {"BHASKERA_KIT": str(kit)}
    done = paths.refresh_scripts(run, env, today="20261210")
    assert sorted(done) == ["eval.sbatch", "serve.sbatch", "submit.sh"]
    assert (run / "submit.sh").read_text() == "new submit" and (run / "submit.sh.before-20261210").read_text() == "old submit"
    assert (run / "eval.sbatch.before-20261210").read_text() == "my edited eval" and (run / "serve.sbatch").read_text() == "brand new"
    assert not (run / "train.sbatch.before-20261210").exists() and (run / "recipes" / "a.yaml").read_text() == "mine"
    assert paths.refresh_scripts(run, env, today="20261210") == [], "nothing changes a second time"
    (kit / "submit.sh").write_text("newer")
    paths.refresh_scripts(run, env, today="20261210")
    assert (run / "submit.sh.before-20261210-2").read_text() == "new submit", "an earlier backup is never overwritten"


def test_the_kit_itself_and_folders_without_submit_are_left_alone(tmp_path):
    kit = tmp_path / "kit"; kit.mkdir(); (kit / "submit.sh").write_text("x")
    other = tmp_path / "other"; other.mkdir()
    assert paths.refresh_scripts(kit, {"BHASKERA_KIT": str(kit)}) == []
    assert paths.refresh_scripts(other, {"BHASKERA_KIT": str(kit)}) == [] and not (other / "submit.sh").exists()
