"""Data jobs (clean, split, tokenize) started from the page are described in /api/state, so the Data page can show them."""
import json

from bhaskera.launcher import hub_state
from bhaskera.launcher import hub_ui

SPLIT = ["tool", "data_tools", "split", "/r/data/clean/openhermes2_5-cleaned.jsonl", "--val-fraction", "0.2",
         "--train-out", "/r/data/split/x/train.jsonl", "--register", "openhermes-v1-split"]
CLEAN = ["tool", "data_tools", "clean", "/r/data/openhermes2_5", "/r/data/clean/o.jsonl", "--register", "openhermes2_5-cleaned"]


def test_split_says_what_it_makes():
    assert hub_state.data_task(SPLIT) == {"action": "split", "label": "Splitting", "source": "openhermes2_5-cleaned.jsonl",
                                          "name": "openhermes-v1-split"}


def test_clean_and_tokenize():
    assert hub_state.data_task(CLEAN)["label"] == "Cleaning"
    assert hub_state.data_task(CLEAN)["source"] == "openhermes2_5"
    tok = hub_state.data_task(["tokenize", "/r/recipes/tokenize-openhermes.yaml"])
    assert tok == {"action": "tokenize", "label": "Tokenizing", "source": "tokenize-openhermes.yaml", "name": ""}


def test_other_jobs_are_not_data_jobs():
    assert hub_state.data_task(["train", "/r/recipes/x.yaml"]) is None
    assert hub_state.data_task([]) is None
    assert hub_state.data_task(["tool", "data_tools", "split", "/x"])["name"] == ""      # no --register: nothing to name


def test_launched_jobs_from_the_run_folder(tmp_path):
    (tmp_path / ".bhaskera").mkdir()
    (tmp_path / ".bhaskera" / "launched.json").write_text(json.dumps({"189164": {"args": SPLIT, "cmd": ""}, "bad": "x"}))
    assert hub_state.launched_jobs(tmp_path) == {"189164": SPLIT}
    assert hub_state.launched_jobs(tmp_path / "missing") == {}
    assert hub_state.launched_jobs(None) == {}


def test_page_has_the_box_and_its_script():
    html = hub_ui.build()
    assert 'id="data-jobs"' in html and "function renderDataJobs" in html and "dataTaskEnded(id, o.datasets)" in html
