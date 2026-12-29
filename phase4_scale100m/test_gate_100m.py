"""Offline FP32 checks. No tokenizer downloads, GPU or external checkpoint needed."""

import json
from collections import Counter

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import distill_gate_100m as distill
import infer_100m as infer
from model_100m import Config, LoopedLM
from train_section import BRANCH_D, depth_plan, parse, run, sha, wsd_schedule

torch.set_num_threads(2)


@pytest.fixture
def example():
    torch.manual_seed(39)
    model = LoopedLM(Config(32, 4, 2, 64, 101)).eval().requires_grad_(False)
    model.inject.weight.add_(0.1 * torch.randn_like(model.inject.weight))
    x = torch.randint(101, (1, 37))
    scores = model.gate_scores(model.first_pass(x)[1])
    threshold = 0.5 * sum(scores.sort().values[0, 17:19]).item()
    return model, x, threshold


def cached(model, x, chunk, **policy):
    decoder = infer.KVDecoder(model, x.size(1), **policy)
    logits, depths = zip(*(decoder.push(part) for part in x.split(chunk, 1)))
    return torch.cat(logits, 1), torch.cat(depths, 1)


@pytest.mark.parametrize("chunk", [1, 7, 37])
@pytest.mark.parametrize("mode", ["fixed1", "fixed2", "dynamic", "budget"])
def test_kv_reference(example, chunk, mode):
    model, x, threshold = example
    if mode.startswith("fixed"):
        k = int(mode[-1])
        policy = {"k": k}
        ref, d = model(x, k=k), torch.full_like(x, k)
    else:
        policy = {"threshold": threshold}
        if mode == "dynamic":
            ref, d = model.gated(x, threshold)
        else:
            policy["target_k"] = 1.3
            first = model.first_pass(x)
            mask = infer.quota(model.gate_scores(first[1]), threshold, 11, 37)
            assert mask.sum() == 11
            ref, d = model.routed_head(*first, mask), 1 + mask.long()
        assert torch.unique(d).numel() == 2
    out, depths = cached(model, x, chunk, **policy)
    assert torch.equal(depths, d)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=0)
    y = x.roll(-1, 1).flatten()
    ce = lambda z: F.cross_entropy(z[0], y).item()
    assert abs(ce(ref) - ce(out)) <= 1e-5


@pytest.mark.parametrize("budget", [None, 1.3, 1.98])
def test_gate_prefix_and_sparse_compute(example, budget):
    model, x, t = example
    changed = x.clone()
    changed[:, 20:] = (changed[:, 20:] + 33) % 101
    a, d = cached(model, x, 1, threshold=t, target_k=budget)
    b, e = cached(model, changed, 1, threshold=t, target_k=budget)
    assert torch.equal(a[:, :20], b[:, :20]) and torch.equal(d[:, :20], e[:, :20])
    calls = Counter()

    def count(layer, args, out):
        calls[layer] += args[0].size(1)

    for block in model.blocks[1:5]:
        for layer in (block.up, block.qkv):
            layer.register_forward_hook(count)
    model.inject.register_forward_hook(count)
    out, depths = cached(model, x, 37, threshold=t, target_k=budget)
    assert torch.equal(depths, d)
    for block in model.blocks[1:5]:
        assert calls[block.up] == calls[block.qkv] == d.sum().item()
    assert calls[model.inject] == (d == 2).sum().item()
    torch.testing.assert_close(a, out, atol=1e-5, rtol=0)


def test_actual_100m_mixed_cache():
    torch.manual_seed(171)
    model = LoopedLM().eval().requires_grad_(False)
    x = torch.randint(0, model.config.vocab_size, (1, 17))
    scores = model.gate_scores(model.first_pass(x)[1]).sort().values
    threshold = scores[0, 7:9].mean().item()
    ref, d = model.gated(x, threshold)
    out, e = cached(model, x, 1, threshold=threshold)
    assert torch.equal(d, e) and d.unique().numel() == 2
    y = x.roll(-1, 1)[0]
    assert abs(F.cross_entropy(ref[0], y) - F.cross_entropy(out[0], y)) <= 1e-5


def test_greedy_and_extremes(example):
    model, x, t = example
    for k, threshold in ((1, 1e6), (2, -1e6)):
        out, d = cached(model, x, 4, threshold=threshold)
        torch.testing.assert_close(out, model(x, k=k), atol=1e-5, rtol=0)
        assert (d == k).all()
    prompt = x[:, :5]
    for token, depth in infer.generate(model, prompt, 8, threshold=t):
        logits, ref = model.gated(prompt, t)
        assert token.item() == logits[0, -1].argmax().item()
        assert depth.item() == ref[0, -1].item()
        prompt = torch.cat((prompt, token), 1)


@pytest.fixture
def shards(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(91)
    (data / "tokenizer.json").write_text("{}")

    def write(name, n):
        file = data / f"{name}.bin"
        rng.integers(1, 101, n, dtype="<u2").tofile(file)
        return {"tokens": n, "sha256": sha(file)}

    meta = {
        "shard_tokens": 157,
        "branch_after": 8,
        "tokenizer": sha(data / "tokenizer.json"),
        "vocab_size": 101,
        "eos": 0,
        "shards": [write(f"section{i}", 157) for i in range(1, 11)],
        "validation": {g: write(f"val_{g}", 27) for g in distill.GROUPS},
    }
    (data / "manifest.json").write_text(json.dumps(meta))
    return data


def train(data, name, section=1, prev=None, *extra):
    out = data.parent / name
    args = [
        "--cpu",
        "--tiny",
        "--data",
        str(data),
        "--out",
        str(out),
        "--section",
        str(section),
        "--seq",
        "4",
        "--batch-tokens",
        "16",
        "--micro",
        "2",
        "--no-checkpoint",
        "--minutes",
        "0",
        "--lr-schedule",
        "wsd",
        "--warmup-tokens",
        "32",
        "--decay-start-tokens",
        "1256",
        "--decay-end-tokens",
        "1570",
        *extra,
    ]
    if prev:
        args.extend(["--resume", str(prev)])
    run(parse(args))
    return out / "latest.pt"


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def test_overlap_rejected():
    a = np.arange(40, dtype="<u2")
    with pytest.raises(ValueError, match="Overlapping"):
        distill.check_disjoint({"train": a[:32], "calibration": a[31:]}, 8)
    with pytest.raises(ValueError, match="Duplicate"):
        distill.check_disjoint({"train": a, "general": a[8:24].copy()}, 8)


@pytest.mark.parametrize("teacher", ["entropy", "delta_ce"])
def test_pipeline(shards, tmp_path, teacher, capsys):
    ck = train(shards, "base", 1, None, "--max-updates", "1")
    digest = sha(ck)
    out = tmp_path / "diagnosis"
    args = ["--checkpoint", str(ck), "--data", str(shards)]
    result = distill.main(
        [
            *args,
            "--out",
            str(out),
            "--teacher",
            teacher,
            "--epochs",
            "2",
            "--train-windows",
            "12",
            "--cal-windows",
            "7",
        ]
    )
    assert digest == sha(ck)
    assert json.loads((out / "results.json").read_text()) == result
    assert "位置固定" in (out / "REPORT.md").read_text(encoding="utf-8")
    assert set(result["thresholds"]) == {f"{k:.2f}" for k in distill.BUDGETS}
    gate = load(out / "gate.pt")
    model, sig = infer.load_model(ck, "cpu")
    assert result["fit"]["body_sha256"] == distill.body_hash(model)
    assert not torch.equal(gate["gate"]["1.weight"], model.gate[1].weight)
    assert len(result["groups"]) == 3
    for g in result["groups"].values():
        assert g["tokens"] == 27 and g["k1_delta"] == g["k1_ce"] - g["k2_ce"]
        for key, row in g["rows"].items():
            assert len(set(row["k2_counts"])) == 1
            assert abs(row["mean_k"] - float(key)) <= 0.125
            assert row["passed"] == (row["ce"] - g["k2_ce"] <= 0.020)
            assert row["beats_both"] == (
                row["ce"] < min(row["position_ce"], row["shuffle_ce"])
            )
    for key, passed in result["all_pass"].items():
        assert passed == all(
            g["rows"][key]["passed"] for g in result["groups"].values()
        )
    with pytest.raises(ValueError, match="nonoverlapping"):
        distill.dataset(shards, sig, 30, 10)
    capsys.readouterr()
    infer.main(
        [
            *args,
            "--gate",
            str(out / "gate.pt"),
            "--ctx",
            "8",
            "16",
            "--steps",
            "5",
            "--budget",
            "1.6",
        ]
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["mean_k"] for row in rows] == pytest.approx([2, 1, 1.6] * 2)
    assert len(rows) == 6 and all(
        r["tokens_per_sec"] > 0 and r["batch"] == 1 for r in rows
    )


def test_real_frozen_parameters_and_labels(example):
    model, x, _ = example
    orig = {n: p.clone() for n, p in model.named_parameters()}
    y = x.roll(-1, 1)
    _, target = distill.features(model, y[0].numpy(), 37, "delta_ce")
    x = x.clone()
    x[0, 0] = 0
    expected = distill.ce(model(x, k=1), y) - distill.ce(model(x, k=2), y)
    torch.testing.assert_close(target, expected[0], atol=0, rtol=0)
    distill.fit(model, y[0].numpy(), 37, "delta_ce", 3, 14)
    for n, p in model.named_parameters():
        if not n.startswith("gate."):
            assert torch.equal(orig[n].view(torch.uint8), p.view(torch.uint8))


def test_plan():
    for n in (10, 100, 6104):
        plan = depth_plan(n, BRANCH_D, 42, True)
        assert len(plan) == n and sum(plan) == 2 * n and plan[-1] == 2
        assert all(
            abs(plan.count(k) / n - p) < 0.001 for k, p in enumerate(BRANCH_D, 1)
        )
    assert depth_plan(10, (0, 0, 0, 1), 0, True) == [4] * 10
    for bad in ["0.3,0.4,0.2", "-1,1,1,0", "nan,0,0,1", "0.4,0.4,0.3,0.2"]:
        with pytest.raises(SystemExit):
            parse(["--data", ".", "--branch", "dynamic", "--k-probs", bad])


def test_ten_shard_resume(shards, tmp_path):
    parent = None
    for section in range(1, 9):
        parent = train(shards, f"s{section}", section, parent)
    # Strip all newly added metadata to exercise migration from format 1.
    state = load(parent)
    state["metrics"] = {
        k: state["metrics"][k] for k in ("loss_sum", "tokens", "overflows", "k_hist")
    }
    torch.save(state, parent)
    assert (
        state["metrics"]["tokens"] == 1256 and state["scheduler"]["_last_lr"][0] == 3e-4
    )
    d = ("--branch", "dynamic", "--k-schedule", "branch_d")
    fixed = load(train(shards, "fixed", 9, parent))
    whole = load(train(shards, "whole", 9, parent, *d))
    partial = train(shards, "partial", 9, parent, *d, "--max-updates", "3")
    with pytest.raises(ValueError, match="Incompatible"):
        train(shards, "bad", 9, partial, *d, "--micro", "1")
    allow = ("--allow-memory-config-change", "--micro", "1", "--checkpoint")
    for flag, value in [("--batch-tokens", "32"), ("--lr", "0.01"), ("--seq", "8")]:
        with pytest.raises(ValueError, match="Incompatible"):
            train(shards, "bad", 9, partial, *d, *allow, flag, value)
    with pytest.raises(ValueError, match="schedule mismatch"):
        train(shards, "bad", 9, partial, "--branch", "dynamic", *allow)
    resumed = train(
        shards,
        "resumed",
        9,
        partial,
        "--branch",
        "dynamic",
        "--k-probs",
        "0.4,0.3,0.2,0.1",
        *allow,
    )
    after = load(resumed)
    assert whole["cursor"] == after["cursor"] == 157
    assert after["step"] == whole["step"] == 90
    assert after["metrics"]["k_hist"] == [4, 83, 2, 1]
    assert after["metrics"]["train_flops"] == fixed["metrics"]["train_flops"]
    assert after["metrics"]["k_tokens"] == [64, 1256 + 45, 32, 16]
    assert after["scheduler"] == whole["scheduler"]
    assert after["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.55 * 3e-4)
    assert after["signature"]["micro"] == 1 and after["signature"]["checkpoint"]

    def records(name):
        return [
            json.loads(line)
            for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()
        ]

    rows = records("partial") + records("resumed")
    assert len(rows) == 10
    for a, b in zip(rows, records("whole"), strict=True):
        for key in (
            "step",
            "cursor",
            "tokens",
            "k",
            "lr_next",
            "step_flops",
            "train_flops",
            "k_tokens",
        ):
            assert a[key] == b[key]
        assert a["lr_next"] == pytest.approx(
            3e-4 * wsd_schedule(a["tokens"], 16, 32, 1256, 1570)
        )
        assert a["ce"] == pytest.approx(b["ce"], abs=1e-5)
    last = load(train(shards, "end", 10, resumed, *d, "--allow-memory-config-change"))
    assert last["metrics"]["tokens"] == 1570 and last["metrics"]["k_hist"] == [
        8,
        86,
        4,
        2,
    ]
    assert last["scheduler"]["_last_lr"][0] == pytest.approx(3e-5)
