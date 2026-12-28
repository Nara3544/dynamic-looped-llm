"""Check the published LM comparisons without checkpoints or CUDA."""

import json
from pathlib import Path

from phase1_lm_gate.experiment import verdict
from phase1_rezero.verdict import validate


def test_frozen_gate_results():
    saved = json.loads(Path("phase1_lm_gate/results.json").read_text())
    rows = saved["rows"]
    assert verdict(rows) == saved["verdict"]
    for budget in saved["budgets"]:
        for domain, metric in rows["margin_" + budget].items():
            for other in ("ouro", "position", "shuffle"):
                assert metric["ce"] < rows[other + "_" + budget][domain]["ce"]
        assert not saved["verdict"]["margin_" + budget]["passed"]


def test_rezero_checkpoints():
    saved = json.loads(Path("phase1_rezero/results.json").read_text())
    validate(saved)
    assert saved["iso"]["strict_verdict"]["passed"]
    final = saved["final"]["strict_verdict"]["tests"]
    assert all(final[str(i)]["passed"] for i in (1, 2, 3))
    misses = [
        (budget, control, domain)
        for budget, result in final["4"]["budgets"].items()
        for control, deltas in result["delta"].items()
        for domain, delta in deltas.items()
        if delta >= 0
    ]
    assert misses == [("1.60", "shuffle", "classic_phil")]


def test_entropy_student_controls():
    saved = json.loads(Path("phase1_distill_gate/results.json").read_text())
    result = saved["verdict"]["mlp_entropy"]
    assert result["tests"] == [True, True, False]
    misses = [
        (budget, domain)
        for budget, domains in result["delta"].items()
        for domain, delta in domains.items()
        if max(delta["position"], delta["shuffle"]) >= 0
    ]
    assert sorted(misses) == [("1.60", "classic_phil"), ("1.80", "classic_phil")]
