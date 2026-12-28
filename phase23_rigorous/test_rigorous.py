"""Run with python -B -m pytest -p no:cacheprovider -q within this directory."""

import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from phase2_reasoning.tasks import candidate

from evaluate import crossed, labels, load, replay
from problems import VOCAB, Q, audit, key, matched, split, trace
from shuffle import analyze, assigned, assignment, budget
from train import HERE, MODELS, SEEDS, build

torch.set_num_threads(2)


def test_tokenizer_and_oracle():
    assert len(set(VOCAB)) == len(VOCAB) == 18
    assert VOCAB.index("+1") != VOCAB.index("-4")
    assert key((2, 5, Q)) == key((2, 12, Q))
    rng = random.Random(123)
    for k in range(1, 7):
        for _ in range(250):
            tokens, y, _ = candidate("state", k, rng)
            x = (
                int(tokens[0]),
                *(VOCAB.index(op + d) for op, d in zip(tokens[1:-1:2], tokens[2:-1:2])),
                Q,
            )
            states, simple, fires = trace(x)
            assert states[-1] == states[-2] == int(y)
            assert simple == (x[0] + sum(int(VOCAB[t]) for t in x[1:-1] if t < 13)) % 5
            assert fires == sum(
                t >= 13 and v == 0 for t, v in zip(x[1:-1], [x[0]] + states[1:-2])
            )
            for j in range(1, k + 1):
                assert states[j] == trace(x[: j + 1] + (Q,))[0][-1]
    # Two fired branches can cancel. Selection must use answer difference.
    states, simple, fires = trace((0, 13, 9, 16, Q))
    assert fires == 2 and states[-1] == simple


def test_disjoint_tokenized_inputs_and_prefixes():
    a = audit()
    assert a["sizes"] == {"train": 57080, "val": 28260, "ood": 32768, "matched": 7930}
    assert all(v == 0 for v in a["full_hits"].values())
    assert all(v == 0 for v in a["equivalent_hits"].values())
    for counts in a["prefix_vs_train"].values():
        assert counts[1]["hits"] == counts[1]["n"]
        assert all(row["hits"] == 0 for d, row in counts.items() if d >= 2)
    for k in range(2, 7):
        y, simple, _ = labels(split(k))
        assert 0 < (y != simple).sum() < len(y)


def test_matched_composition():
    for group in matched():
        assert len(set(group)) == 10
        assert len({tuple(sorted(x[1:-1])) for x in group}) == 1
        assert all(len(x) == 8 and x[-1] == Q for x in group)
        for block in (group[:5], group[5:]):
            assert [x[0] for x in block] == list(range(5))
            assert len({x[1:] for x in block}) == 1
            assert len({trace(x)[2] for x in block}) > 1


def test_equal_params_and_shared_initial_weights():
    dynamic, fixed, dense = [build(n, 42) for n in MODELS]
    assert [m.loops for m in (dynamic, fixed, dense)] == [4, 2, 1]
    assert {
        sum(p.numel() for p in m.parameters()) for m in (dynamic, fixed, dense)
    } == {149569}
    for k, v in fixed.state_dict().items():
        assert torch.equal(v, dense.state_dict()[k])
        ref = dynamic.state_dict()[k]
        if ref.shape != v.shape:
            v = (
                v[:, :128]
                if "down" in k
                else v.view(2, 129, 64)[:, :128].reshape(-1, 64)
            )
        assert torch.equal(v, ref)


@torch.inference_mode()
@pytest.mark.parametrize("name", MODELS)
def test_causal_suffix_and_truncation(name):
    model = build(name, 43).eval()
    x = torch.tensor(split(6)[:7])

    def paths(a):
        if name != "DynamicB4":
            return [model(a)]
        hard = model(a, hard=True, sparse=False)
        soft = model(a, hard=False)
        return [
            hard["logits"],
            hard["loops"],
            hard["continuation"],
            soft["logits"],
            soft["loops"],
            soft["continuation"],
            replay(model, a, 1 + a % 4),
        ]

    ref = paths(x)
    for cut in range(1, x.shape[1]):
        changed = x.clone()
        changed[:, cut:] = (x[:, cut:] + 3) % len(VOCAB)
        for other in (changed, x[:, :cut]):
            for u, v in zip(ref, paths(other), strict=True):
                torch.testing.assert_close(u[:, :cut], v[:, :cut], atol=1e-6, rtol=0)


@torch.inference_mode()
def test_hard_replay_and_forced_k():
    model = build("DynamicB4", 44).eval()
    x = torch.tensor(split(5)[:16])
    hard = model(x, hard=True, sparse=False)
    torch.testing.assert_close(
        hard["logits"], replay(model, x, hard["loops"]), atol=0, rtol=0
    )
    for k in range(1, 5):
        forced = replay(model, x, torch.full_like(x, k))
        model.loops = k
        model.config.tau = 0.0
        out = model(x, hard=True, sparse=False)
        assert (out["loops"] == k).all()
        model.loops = 4
        torch.testing.assert_close(forced, out["logits"], atol=0, rtol=0)


def test_shuffle_budget_and_permutation():
    rng = np.random.default_rng(1)
    schedules = rng.integers(1, 5, (23, 10, 8))
    for perm in assignment(rng, 23, 10, 50):
        shuffled = assigned(schedules, perm)
        np.testing.assert_array_equal(np.sort(perm, 1), np.tile(np.arange(10), (23, 1)))
        np.testing.assert_array_equal(schedules.sum(1), shuffled.sum(1))
        np.testing.assert_array_equal(budget(schedules), budget(shuffled))
        assert schedules.sum() == shuffled.sum() and not np.array_equal(
            schedules, shuffled
        )


@torch.inference_mode()
def test_donor_grid_and_exact_null():
    model = build("DynamicB4", 42).eval()
    groups = matched()[:3]
    schedules, grid = crossed(model, groups, "cpu")
    x = torch.tensor(groups)
    for i in range(10):
        donor = torch.tensor(schedules[:, i : i + 1]).expand(-1, 10, -1)
        pred = replay(model, x.flatten(0, 1), donor.flatten(0, 1))[:, -1].argmax(-1)
        np.testing.assert_array_equal(grid[:, :, i].ravel(), pred.numpy())
    y, _, fires = labels(list(itertools.chain.from_iterable(groups)))
    for same in (False, True):
        rows = analyze(
            np.stack([schedules] * 3), np.stack([grid] * 3), y, fires, same, draws=50
        )
        values = rows["by_fire"]["all"]
        assert values["learned"]["mean"] == pytest.approx(
            (grid.diagonal(axis1=1, axis2=2).ravel() == y).mean()
        )
        if same:
            part = grid[0, :5, :5] == y[:5, None]
            assert np.mean(
                [part[np.arange(5), p].mean() for p in itertools.permutations(range(5))]
            ) == pytest.approx(part.mean())
        else:
            assert values["shuffled"]["mean"] == pytest.approx(
                (grid == y.reshape(-1, 10, 1)).mean()
            )


def test_saved_trials():
    """When results are present, recheck actual checkpoints, predictions and budgets."""
    if not (HERE / "results.json").exists():
        pytest.skip("Run aggregate.py first to verify published trials")
    from aggregate import experiment_one, read_outputs

    result = json.loads((HERE / "results.json").read_text())
    if not any((HERE / name).exists() for name in result["checksums"]):
        pytest.skip("Requires locally generated trial checkpoints and predictions")
    for filename, digest in result["checksums"].items():
        assert hashlib.sha256((HERE / filename).read_bytes()).hexdigest() == digest
    outputs, meta = read_outputs()
    assert result["training"] == meta
    assert result["experiment1"] == experiment_one(outputs)
    assert result["split"] == json.loads(json.dumps(audit()))
    dy = outputs["DynamicB4"]
    y, _, fires = labels(list(itertools.chain.from_iterable(matched())))
    for key_name, same in (("within_bag", False), ("within_order", True)):
        refreshed = analyze(dy["schedules"], dy["grid"], y, fires, same, draws=25)
        assert result["experiment2"][key_name]["budget"] == refreshed["budget"]
        assert result["experiment2"][key_name]["by_fire"] == refreshed["by_fire"]
    for i, seed in enumerate(SEEDS):
        assert (
            int(dy["schedules"][i].sum())
            == result["experiment2"]["within_bag"]["budget"][i]["total"]
        )
        # Fixed-length replacement must give identical hard decisions and logits.
        # Double precision on CPU for the changed-shape truncation check.
        for name in MODELS:
            model = load(name, seed, "cpu").double()
            x = torch.tensor(split(6)[:24])

            @torch.inference_mode()
            def run(a, m=model, dynamic=name == "DynamicB4"):
                if not dynamic:
                    return [m(a)]
                out = m(a, hard=True, sparse=False)
                return [out["logits"], out["loops"], out["continuation"]]

            ref = run(x)
            for cut in range(1, x.size(1)):
                alt = x.clone()
                alt[:, cut:] = (alt[:, cut:] + 3) % len(VOCAB)
                for other, atol in ((alt, 0.0), (x[:, :cut], 1e-9)):
                    for u, v in zip(ref, run(other), strict=True):
                        torch.testing.assert_close(
                            u[:, :cut], v[:, :cut], rtol=0, atol=atol
                        )
