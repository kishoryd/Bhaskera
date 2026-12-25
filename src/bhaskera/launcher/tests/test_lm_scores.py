"""Benchmark scores for the page: base and tuned values, the error margin of the change, and whether it is beyond the noise."""
from __future__ import annotations

from bhaskera.launcher import hub_state


def _metric(folder, name, value):
    (folder / name).write_text(f"1700000000000 {value} 0\n")


def test_a_change_is_marked_only_when_it_is_bigger_than_twice_its_margin(tmp_path):
    _metric(tmp_path, "lmeval_arc_easy_acc_base", 0.70)
    _metric(tmp_path, "lmeval_arc_easy_acc_tuned", 0.72)
    _metric(tmp_path, "lmeval_arc_easy_acc_noise", 0.015)
    _metric(tmp_path, "lmeval_gsm8k_exact_match_base", 0.40)
    _metric(tmp_path, "lmeval_gsm8k_exact_match_tuned", 0.50)
    _metric(tmp_path, "lmeval_gsm8k_exact_match_noise", 0.02)
    _metric(tmp_path, "lmeval_mine_contains_base", 0.3)
    _metric(tmp_path, "lmeval_mine_contains_tuned", 0.6)
    _metric(tmp_path, "lmeval_mmlu_acc_base", 0.55)              # a base model benchmarked as it is
    sc = hub_state._lm_eval_scores(tmp_path)
    assert sc["arc_easy_acc"]["sig"] is False and sc["gsm8k_exact_match"]["sig"] is True
    assert sc["mine_contains"]["sig"] is None and sc["mmlu_acc"] == {"base": 0.55, "sig": None}
