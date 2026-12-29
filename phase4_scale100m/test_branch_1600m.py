"""Offline tests of the 1.6B fork, using only small CPU models."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

import branch_1600m as branch
import causal_diag_100m as diag
import train_section as train
from infer_100m import KVDecoder
from model_100m import Config, LoopedLM


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        model = LoopedLM(Config(32, 4, 2, 64, 53)).eval().requires_grad_(False)
        model.inject.weight.add_(torch.randn_like(model.inject.weight) * 0.03)
        yield model, torch.randint(1, 53, (1, 16))


@pytest.mark.parametrize("pattern", ["1", "0", "1010"])
@torch.inference_mode()
def test_shared_only_sequential_cache(tiny, pattern):
    model, x = tiny
    active = torch.tensor([[v == "1" for v in pattern * (16 // len(pattern))]])
    first = model.first_pass(x)
    actual = diag.shared_only_head(model, first, active)
    normal = model.routed_head(*first, active)
    shallow = KVDecoder(model, x.size(1), k=1)
    routed = KVDecoder(model, x.size(1), threshold=0)
    seq = []
    for i, token in enumerate(x.split(1, dim=1)):
        shallow.push(token)
        routed.threshold = -1e6 if active[0, i] else 1e6
        seq.append(routed.push(token)[0])
        # The current logits are final before changing the last KV slot.
        routed.cache[-1, ..., i, :] = shallow.cache[-1, ..., i, :]
    torch.testing.assert_close(actual, torch.cat(seq, 1), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(actual[:, 0], normal[:, 0])
    if active.any():
        assert (actual[:, 1:] - normal[:, 1:]).abs().max() > 1e-4
    else:
        torch.testing.assert_close(actual, normal)


def test_clustered_bootstrap_and_exchange_counts(tiny):
    model, x = tiny
    stream = x[0].numpy()
    result = diag.diagnose(model, stream, 6, 1.5, -1e6, samples=4, bootstrap=500)
    assert result["exchange_unique_per_window"] == [1, 1, 1]
    assert result["exchange_unique_total"] == 3
    assert result["exchange_unique_histogram"] == {"1": 3}
    assert result["sampled_count"] == 8
    rows = result["interventions"]
    for r in rows:
        assert r["shared_memory_gain"] == r["F"]["00"] - r["F"]["10"]
        assert r["shallow_final_gain"] == r["F"]["11"] - r["F"]["10"]
    # Independently redraw whole clusters and recompute the weighted ratio.
    draws = np.random.default_rng([42, 1]).integers(3, size=(500, 3))
    means = []
    for draw in draws:
        sample = [r for w in draw for r in rows if r["window"] == w]
        means.append(sum(r["Y"] for r in sample) / len(sample))
    assert result["ci95"]["Y"] == pytest.approx(np.quantile(means, [0.025, 0.975]))
    assert result["ci95"]["Y"][0] < result["ci95"]["Y"][1]
    assert result["shared_only_minus_k2"] == pytest.approx(
        result["shared_only_ce"] - result["fixed"][1]
    )


def test_paired_ce_recomputes_lottery_and_tail():
    # Unequal quotas and lengths make a mean of per-window L12 incorrect.
    table = [
        [6, 2, 20, 5, 10, 5, 10, 0, *([0] * 8)],
        [3, 1, 10, 7, 5, 7, 5, 0, *([0] * 8)],
        [1, 1, 8, 1, 2, 1, 2, 0, *([0] * 8)],
    ]
    result = diag._summarize(table, 200, 7)
    assert result["gate_minus_L12"] == pytest.approx(1.7 - 0.6 * 3.8 - 0.4 * 1.3)
    assert result["ci95"]["shared_only_minus_k2"] == [0, 0]
    assert result["ci95"]["routed_shared_only_minus_gate"] == [0, 0]
    assert result["ci95"]["Y"] is None
    assert all(v is None for v in diag._summarize(table[:1], 10, 1)["ci95"].values())
    assert all(v is None for v in diag._summarize(table, 0, 1)["ci95"].values())
    json.dumps(result, allow_nan=False)


def test_preset_and_window_size(tiny, tmp_path, monkeypatch):
    model, x = tiny
    stream = np.tile(x[0].numpy(), 256)
    monkeypatch.setattr(
        diag,
        "load_experiment",
        lambda *args: (
            model,
            stream,
            {"seq": 16, "threshold": -1e6, "group": "general"},
        ),
    )
    args = [
        "--data",
        ".",
        "--out",
        str(tmp_path),
        "--checkpoint",
        "unused",
        "--preset",
        "512x4",
        "--budget",
        "1.5",
    ]
    with pytest.raises(SystemExit):
        diag.main(args)
    with pytest.raises(SystemExit):
        diag.main([*args, "--samples", "2"])
    # Exercise all 512 windows with a cheap deterministic intervention.
    monkeypatch.setattr(
        diag,
        "intervention",
        lambda *args: dict(t=args[-1], exchange=4, **dict.fromkeys(diag.INTERIOR, 0.0)),
    )
    r = diag.main([*args, "--window-size", "8", "--bootstrap", "40"])
    assert r["seq"] == 8 and r["checkpoint_seq"] == 16
    assert r["windows"] == 512 and r["sampled_count"] == 2048
    assert len({row["offset"] for row in r["interventions"]}) == 2048
    assert r["exchange_unique_total"] == 512
    assert "95% CI" in (tmp_path / "causal.md").read_text()


def test_fork_and_resume_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(branch, "SHARD", 160)
    monkeypatch.setattr(branch, "SHORT", 80)
    (tmp_path / "tokenizer.json").write_text("{}")
    rng = np.random.default_rng(71)
    shards = []
    for i in range(1, 11):
        file = tmp_path / f"section{i}.bin"
        rng.integers(1, 53, 160, dtype="<u2").tofile(file)
        shards.append({"sha256": train.sha(file)})
    meta = {
        "tokenizer": train.sha(tmp_path / "tokenizer.json"),
        "vocab_size": 53,
        "eos": 0,
        "shard_tokens": 160,
        "shards": shards,
        "branch_after": 8,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    base = ["--tiny", "--data", str(tmp_path)]
    parent = tmp_path / "fixed8" / "latest.pt"
    for i in range(1, 9):
        train.run(
            train.parse(
                [
                    *base,
                    "--section",
                    str(i),
                    "--out",
                    str(parent.parent),
                    "--lr-schedule",
                    "wsd",
                    "--warmup-tokens",
                    "32",
                    "--decay-start-tokens",
                    "1280",
                    "--decay-end-tokens",
                    "1600",
                    "--cpu",
                    "--seq",
                    "4",
                    "--batch-tokens",
                    "16",
                    "--micro",
                    "2",
                    "--no-checkpoint",
                    *(["--resume", str(parent)] if i > 1 else []),
                ]
            )
        )
    before = train.sha(parent)

    def launch(action, prev):
        state = torch.load(prev, weights_only=True, map_location="cpu")
        args = branch.train_args(action, state, tmp_path, "cpu")
        out = tmp_path / action
        train.run(train.parse([*base, "--out", str(out), "--resume", str(prev), *args]))
        return out / "latest.pt"

    for name in ("mix20", "mix40", "fixed"):
        path = launch(name, parent)
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["metrics"]["tokens"] == 1360 and state["cursor"] == 80
        assert state["metrics"]["k_tokens"][2:] == [0, 0]
        if name in branch.PROBS:
            assert state["metrics"]["k_probs"] == tuple(
                map(float, branch.PROBS[name].split(","))
            )
            with pytest.raises(ValueError):
                launch("finish9", path)
    final = launch("finish10", launch("finish9", tmp_path / "fixed/latest.pt"))
    assert torch.load(final, weights_only=True)["metrics"]["k_tokens"] == [
        0,
        1600,
        0,
        0,
    ]
    assert train.sha(parent) == before
    with pytest.raises(ValueError):
        launch("finish10", parent)


def test_production_short_run(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"branch_after": 8, "shard_tokens": 200_000_000, "shards": [{}] * 10}
        )
    )
    sig = {
        "data": train.sha(manifest),
        "world": 1,
        "device": "cpu",
        "variant": "looped",
        "lr_schedule": "wsd",
        "decay_start_tokens": 1_600_000_000,
        "decay_end_tokens": 2_000_000_000,
        "warmup_tokens": 40_000_000,
        "seq": 512,
        "micro": 16,
        "batch_tokens": 32768,
        "amp": "fp32",
        "lr": 3e-4,
        "seed": 42,
        "checkpoint": False,
        "deterministic": False,
        "config": asdict(Config()),
    }
    state = {
        "signature": sig,
        "branch": "fixed",
        "section": "8",
        "cursor": 200_000_000,
        "complete": True,
        "metrics": {"tokens": 1_600_000_000},
    }
    for action in ("mix20", "mix40", "fixed"):
        parsed = train.parse(
            [
                "--data",
                str(tmp_path),
                *branch.train_args(action, state, tmp_path, "cpu"),
            ]
        )
        assert (
            parsed.max_updates == 1526 and parsed.micro == 16 and not parsed.checkpoint
        )
        assert parsed.max_updates * parsed.batch_tokens == 50_003_968


def test_verdict_requires_all_controls_and_speed():
    row = {"mean_k": 1.4, "ce": 3.01, "position_ce": 3.03, "shuffle_ce": 3.02}
    result = {
        "groups": {
            g: {
                "k1_ce": 3.1,
                "k2_ce": 3,
                "rows": {k: row.copy() for k in branch.BUDGETS},
            }
            for g in diag.GROUPS
        }
    }
    timings = [
        {"policy": "gate_" + k, "ctx": ctx, "speedup_vs_k2": 1.10}
        for k in branch.BUDGETS
        for ctx in branch.CONTEXTS
    ]
    assert all(x["pass"] for x in branch.summarize(result, timings, result).values())
    result["groups"]["general"]["rows"]["1.30"]["ce"] = 3.021
    result["groups"]["modern_phil"]["rows"]["1.40"]["position_ce"] = 3.01
    assert not any(
        x["pass"] for x in branch.summarize(result, timings[:-1], result).values()
    )
