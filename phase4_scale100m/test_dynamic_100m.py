"""Offline numerical, causal, accounting and end-to-end tests for the new path."""

import itertools
import json
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import bench_dynamic_100m as bench
import train_dynamic_100m as train
from causal_diag_100m import shared_only_head
from distill_gate_100m import GROUPS, body_hash, ce
from dynamic_100m import (
    BenefitGate,
    BudgetFeedback,
    DynamicKV,
    HaltProjection,
    routed,
    shallow_logits,
)
from dynamic_data_100m import BUDGETS, batches, load_policy, model_and_data
from dynamic_quality_100m import evaluate, summarize
from dynamic_teacher_100m import counterfactual_logits, linearized_teacher
from infer_100m import quota
from model_100m import Config, LoopedLM
from train_section import sha


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def example():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        model = LoopedLM(Config(32, 4, 2, 64, 101)).eval().requires_grad_(False)
        model.inject.weight.add_(0.04 * torch.randn_like(model.inject.weight))
        x = torch.randint(101, (1, 37))
        yield model, x, x.roll(-1, 1)


def policy(model, x, own=False, extra=True):
    halt = HaltProjection(model, True, own).eval().requires_grad_(False)
    for p in halt.parameters():
        p.add_(0.017 * torch.randn_like(p))
    gate = BenefitGate(model.config.d_model, 32, extra).eval().requires_grad_(False)
    scores = gate(*model.first_pass(x)[:2])
    cut = float(scores.sort().values[0, 17:19].mean())
    return halt, gate, cut


def replay(model, x, chunk, **cfg):
    engine = DynamicKV(model, x.size(1), **cfg)
    logits, depths = zip(*(engine.push(piece) for piece in x.split(chunk, 1)))
    return torch.cat(logits, 1), torch.cat(depths, 1), engine


@pytest.mark.parametrize(
    "frac,own", [(1.0, False), (1.0, True), (0.0, False), (0.5, False)]
)
@pytest.mark.parametrize("chunk", [1, 7, 37])
def test_cache_reference_and_prefix(example, frac, own, chunk):
    m, x, y = example
    halt, gate, threshold = policy(m, x, own)
    cfg = {
        "halt": halt,
        "gate": gate,
        "threshold": threshold,
        "target_k": 1.4,
        "fraction": frac,
    }
    first = m.first_pass(x)
    mask = quota(gate(*first[:2]), threshold, 15, 37)
    expected = routed(m, first, halt, mask, fraction=frac)
    actual, depths, cache = replay(m, x, chunk, **cfg)
    assert torch.equal(depths, mask.long() + 1) and cache.remaining == 0
    assert int(mask.sum()) == 15
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    assert abs(float(ce(actual, y).mean() - ce(expected, y).mean())) <= 1e-5
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    changed = x.clone()
    changed[:, 18:] = (changed[:, 18:] + 17) % 101
    other = m.first_pass(changed)
    assert torch.equal(gate(*first[:2])[:, :18], gate(*other[:2])[:, :18])
    alt, alt_depth, cache2 = replay(m, changed, chunk, **cfg)
    for a, b in ((actual, alt), (depths, alt_depth)):
        assert torch.equal(a[:, :18], b[:, :18])
    assert torch.equal(cache.cache[..., :18, :], cache2.cache[..., :18, :])
    if chunk != 1:
        _, _, single = replay(m, x, 1, **cfg)
        torch.testing.assert_close(cache.cache, single.cache, atol=1e-5, rtol=0)


def test_matches_existing_private_diagonal_and_routed(example):
    m, x, _ = example
    halt = HaltProjection(m).requires_grad_(False)
    first = m.first_pass(x)
    mask = (x % 3) == 0
    for frac, ref in [
        (1.0, m.routed_head(*first, mask)),
        (0.0, shared_only_head(m, first, mask)),
    ]:
        torch.testing.assert_close(
            routed(m, first, halt, mask, fraction=frac), ref, atol=1e-6, rtol=0
        )
    for k in [1, 2]:
        out, d, _ = replay(m, x, 5, k=k)
        torch.testing.assert_close(out, m(x, k=k), atol=1e-6, rtol=0)
        assert (d == k).all()
    torch.testing.assert_close(shallow_logits(m, first, halt), m(x, k=1))


@pytest.mark.parametrize("budget", [1.0, 1.3, 1.5, 2.0, None])
def test_sparse_projection_cost_and_endpoints(example, budget):
    model, x, _ = example
    halt, gate, threshold = policy(model, x)
    counts = Counter()

    def add(layer, args, out):
        counts[layer] += args[0].size(1)

    for layer in [
        halt.proj,
        model.inject,
        *[part for m in model.blocks for part in (m.up, m.qkv)],
    ]:
        layer.register_forward_hook(add)
    with torch.profiler.record_function("cached"):
        out, d, _ = replay(
            model, x, 6, gate=gate, halt=halt, threshold=threshold, target_k=budget
        )
    n = int((d == 2).sum())
    if budget is not None:
        assert n == round((budget - 1) * x.size(1))
    assert counts[halt.proj] == x.size(1) - n and counts[model.inject] == n
    for block in model.blocks[1:5]:
        assert counts[block.qkv] == counts[block.up] == x.size(1) + n
    assert counts[model.blocks[-1].up] == x.size(1)
    if n == 0:
        torch.testing.assert_close(
            out, shallow_logits(model, model.first_pass(x), halt), atol=1e-6, rtol=0
        )
    if n == x.size(1):
        torch.testing.assert_close(out, model(x, k=2), atol=1e-6, rtol=0)


def test_one_vocabulary_pass_and_no_second_gate(example, monkeypatch):
    model, x, _ = example
    halt, gate, threshold = policy(model, x)
    calls = []
    orig = F.linear

    def count(h, w, *args, **kwargs):
        if w is model.embed.weight:
            calls.append(h.size(1))
        return orig(h, w, *args, **kwargs)

    monkeypatch.setattr(F, "linear", count)
    engine = DynamicKV(
        model, 37, halt=halt, gate=gate, threshold=threshold, target_k=1.3
    )
    engine.begin_window(29)
    engine.push(x[:, :29], last_only=True)
    assert engine.remaining == 0
    engine.begin_window(8)
    for v in x[:, 29:].split(1, 1):
        engine.push(v, last_only=True)
    assert calls == [1] * 9 and engine.remaining == 0
    with pytest.raises(ValueError):
        engine.push(x[:, :1])


def test_b1_greedy_uses_own_predictions_and_resets_only_budget(example):
    m, x, _ = example
    prompt = x[:, :9]
    halt, gate, th = policy(m, x, True)
    cfg = {"halt": halt, "gate": gate, "threshold": th, "target_k": 1.4}
    ids, trace, row = bench.run_decode(m, prompt, 11, **cfg)
    seq = prompt.clone()
    expected = []
    for i in range(12):
        first = m.first_pass(seq)
        s = gate(*first[:2])
        pre = quota(s[:, :9], th, 4, 9)
        after = quota(s[:, 9:], th, 4, 11)
        logits = routed(m, first, halt, torch.cat((pre, after), 1))
        token = logits[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat((seq, token), 1)
        if i:
            expected.append(token)
            assert trace[0, i - 1].item() == 1 + int(after[0, -1])
    assert torch.equal(torch.cat(expected, 1), ids)
    assert row["mean_k"] == pytest.approx(1 + 4 / 11)
    assert row["prompt_mean_k"] == pytest.approx(1 + 4 / 9)
    assert row["tokens_per_sec"] > 0 and row["prefill_seconds"] > 0


def test_private_memory_teacher_is_a_tail_derivative(example):
    m, x, y = example
    halt, _gate, _ = policy(m, x, True)
    first = m.first_pass(x)
    mask = (x % 3) > 0
    a, b = counterfactual_logits(m, first, halt, mask.float(), mask.float())
    direct, s, c = linearized_teacher(m, first, halt, y, mask)
    torch.testing.assert_close(
        torch.where(mask[..., None], b, a),
        routed(m, first, halt, mask),
        atol=1e-6,
        rtol=0,
    )
    assert s[0, -1] == c[0, -1] == 0
    t = 7
    variants = []
    for value in (False, True):
        changed = mask.clone()
        changed[0, t] = value
        variants.append(ce(routed(m, first, halt, changed), y)[0, t])
    assert direct[0, t].item() == pytest.approx(
        float(variants[0] - variants[1]), abs=2e-6
    )
    for i, grad in enumerate((s, c)):
        values = []
        for delta in (-0.01, 0.01):
            args = [mask.float(), mask.float()]
            args[i][0, t] += delta
            z0, z1 = counterfactual_logits(m, first, halt, *args)
            assert torch.equal(a[:, : t + 1], z0[:, : t + 1]) and torch.equal(
                b[:, : t + 1], z1[:, : t + 1]
            )
            values.append(
                ce(torch.where(mask[..., None], z1, z0), y)[0, t + 1 :].double().sum()
            )
        assert grad[0, t].item() == pytest.approx(
            float((values[0] - values[1]) / 0.02), abs=0.0003
        )


def test_invalid_configs_and_no_future(example):
    model, x, _ = example
    halt, gate, th = policy(model, x)
    for params in [
        {"gate": gate},
        {"threshold": th},
        {"target_k": 1.3},
        {"fraction": 1.1},
        {"k": 3},
    ]:
        with pytest.raises(ValueError):
            DynamicKV(model, 40, **params)
    engine = DynamicKV(model, 10, halt=halt, gate=gate, threshold=th)
    for bad in [x, x[:, :0], x[0], x.expand(2, -1)]:
        with pytest.raises(ValueError):
            engine.push(bad)
    assert engine.pos == 0


def test_real_width_cached_fp32():
    torch.manual_seed(221)
    m = LoopedLM().requires_grad_(False).eval()
    x = torch.randint(m.config.vocab_size, (1, 17))
    halt, gate, cut = policy(m, x)
    ref = bench.audit(
        m, x[0].numpy(), halt, gate, {"thresholds": dict.fromkeys(BUDGETS, cut)}, 16
    )
    assert (
        max(c["absolute_ce_error"] for row in ref.values() for c in row["checks"])
        <= 1e-5
    )


def test_aggregation_and_no_cpu_promotion():
    rows = []
    for key, i in itertools.product(("fixed2", *BUDGETS), range(2)):
        rows.append(
            {
                "policy": key,
                "prompt": i,
                "repeat": 0,
                "steps": 30,
                "mean_k": 2 if key == "fixed2" else float(key),
                "prefill_seconds": 1,
                "decode_seconds": [5, 7][i] if key == "fixed2" else [2, 6][i],
            }
        )
    out = bench.aggregate(rows, 42)
    assert out["1.30"]["speedup_vs_k2"] == pytest.approx(1.5)
    assert out["1.30"]["tokens_per_sec"] == pytest.approx(60 / 8)
    passed = {g: {"rows": {k: {"quality_pass": True} for k in BUDGETS}} for g in GROUPS}
    speed = {ctx: {"policies": out} for ctx in ("128", "512")}
    for hardware, values, ok in (
        (False, speed, False),
        (True, speed, True),
        (True, {}, False),
    ):
        assert bench.verdict(passed, values, hardware)["1.30"]["rtx4060ti_pass"] is ok
    with pytest.raises(ValueError):
        bench.aggregate(rows[:-1], 42)


def test_tail_lottery_and_decomposition():
    data = [[5, 2, 21, 18, 20, 18, 19, 20, 17], [2, 1, 6, 5, 5, 4, 6, 6, 4]]
    row = summarize(data, 80, 42)
    assert row["L12"] == pytest.approx((27 * 4 + 23 * 3) / 49)
    assert row["adapted_L12"] == pytest.approx((25 * 4 + 23 * 3) / 49)
    assert row["minus_L12"] == pytest.approx(
        row["exit_effect"] + row["selection_effect"] + row["history_effect"]
    )
    assert row["mean_k"] == pytest.approx(1 + 3 / 7)
    assert row["ci95"]["minus_L12"] is not None
    assert summarize(data[:1], 60, 42)["ci95"]["minus_L12"] is None


@pytest.mark.parametrize("mode", ["norm", "linear", "terminal", "linear_terminal"])
def test_new_training_is_frozen_and_teachers_are_real(example, mode):
    model, x, y = example
    before = body_hash(model)
    stream = x[0].numpy()
    halt = HaltProjection(model, True, "terminal" in mode).requires_grad_(False)
    train.fit_memory(model, halt, stream, 6, 2, 4)
    train.fit_exit(model, halt, stream, 6, 2, mode, 0.2)
    first = model.first_pass(x)
    targ = train.benefit_targets(model, first, halt, y)
    one = shallow_logits(model, first, halt)
    two = model(x, k=2)
    torch.testing.assert_close(targ["gain"], ce(one, y) - ce(two, y), atol=1e-6, rtol=0)
    kl = F.kl_div(one.log_softmax(-1), two.softmax(-1), reduction="none").sum(-1)
    torch.testing.assert_close(targ["kl"], kl, atol=2e-6, rtol=0)
    gates = {k: BenefitGate(32, 16) for k in ("kl", "entropy", "gain", "blend")}
    train.fit_gates(model, halt, stream, 6, 2, gates)
    assert body_hash(model) == before and not any(
        p.grad is not None for p in model.parameters()
    )


def test_cli_roundtrip_integrity_and_quality(tmp_path, example):
    m, _, _ = example
    root = tmp_path / "data"
    root.mkdir()
    generator = np.random.default_rng(121)

    def put(name, length):
        f = root / name
        generator.integers(1, 101, length, dtype="<u2").tofile(f)
        return {"tokens": length, "sha256": sha(f)}

    meta = {
        "shard_tokens": 213,
        "shards": [put("section1.bin", 213)],
        "validation": {g: put(f"val_{g}.bin", 27) for g in GROUPS},
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(meta))
    sig = {
        "config": asdict(m.config),
        "variant": "looped",
        "seq": 8,
        "data": sha(manifest),
    }
    cp = tmp_path / "source.pt"
    torch.save({"signature": sig, "model": m.state_dict()}, cp)
    before = sha(cp)
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "eval"
    common = ["--checkpoint", str(cp), "--data", str(root)]
    train_args = [
        *common,
        "--out",
        str(fit_dir),
        "--exit-windows",
        "8",
        "--gate-windows",
        "7",
        "--cal-windows",
        "4",
        "--ridge-windows",
        "3",
        "--batch",
        "2",
        "--width",
        "16",
    ]
    train.main(train_args)
    with pytest.raises(SystemExit):
        train.main(train_args)
    policy_path = fit_dir / "policy.pt"
    legacy = tmp_path / "legacy.pt"
    torch.save(
        {
            "gate": m.gate.state_dict(),
            "teacher": "entropy",
            "checkpoint_sha256": before,
            "thresholds": dict.fromkeys(BUDGETS, 0.1),
        },
        legacy,
    )
    result = bench.main(
        [
            *common,
            "--policy",
            str(policy_path),
            "--out",
            str(out_dir),
            "--ctx",
            "8",
            "16",
            "--steps",
            "5",
            "--prompts",
            "1",
            "--repeats",
            "2",
            "--bootstrap",
            "60",
            "--full-replay",
            "--components",
            "--legacy-gate",
            str(legacy),
        ]
    )
    assert result == json.loads((out_dir / "results.json").read_text())
    assert result["checkpoint_sha256"] == sha(cp) == before
    assert result["components"]["legacy_sha256"] == sha(legacy)
    assert (out_dir / "general_components.json").is_file()
    assert not any(v["rtx4060ti_pass"] for v in result["verdict"].values())
    loaded, parts, signature = model_and_data(cp, root, "cpu", 8, 7, 4)
    halt, gate, cal, _ = load_policy(policy_path, loaded, signature)
    with pytest.raises(ValueError, match="match"):
        load_policy(policy_path, loaded, {**signature, "checkpoint_sha256": "wrong"})
    g = evaluate(loaded, parts["general"], 8, 1, halt, gate, cal, repeats=20)
    for key, row in result["groups"]["general"]["rows"].items():
        assert row["tokens"] == 27 and row["deep"] == sum(
            round((float(key) - 1) * n) for n in (8, 8, 8, 3)
        )
        assert row["ce"] == pytest.approx(g["rows"][key]["ce"], abs=1e-5)
        arms = result["components"]["groups"]["general"][key]
        assert arms["ce"]["all"] == pytest.approx(row["ce"], abs=1e-5)
        assert "old_entropy" in arms["ce"]
        actual = []
        for x, y in batches(parts["general"], 1, "cpu", 8):
            output, _, _ = replay(
                loaded,
                x,
                1,
                gate=gate,
                halt=halt,
                threshold=cal["thresholds"][key],
                feedback=BudgetFeedback.from_calibration(cal),
                target_k=float(key),
            )
            actual.append(ce(output, y).sum().item())
        assert row["ce"] == pytest.approx(sum(actual) / 27, abs=1e-5)
        saved = json.loads((out_dir / "general_replay.json").read_text())
        assert len(saved["rows"]) == 4
        check = result["full_replay"]["general"][key]
        assert saved["summary"][key] == check
        assert check["deep"] == row["deep"] and check["tokens"] == 27
        assert check["sequential_ce"] == pytest.approx(sum(actual) / 27, abs=1e-5)
        for name, delta in check["minus_controls"].items():
            assert delta == pytest.approx(row["minus_" + name], abs=1e-5)
    with pytest.raises(ValueError, match="nonoverlapping"):
        model_and_data(cp, root, "cpu", 12, 12, 3)
    (root / "val_general.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Corrupt data"):
        model_and_data(cp, root, "cpu", 8, 7, 4)


@pytest.mark.parametrize("chunk", [1, 4, 37])
@pytest.mark.parametrize("budget", [1.0, 1.3, 1.5, 2.0])
def test_feedback_counts_prefix_and_cache(example, chunk, budget):
    from dynamic_100m import route

    m, x, y = example
    halt, gate, cut = policy(m, x)
    curve = BudgetFeedback(tuple(torch.linspace(-0.4, 0.4, 129).tolist()), 8)
    n = round((budget - 1) * 37)
    f = m.first_pass(x)
    scores = gate(*f[:2])
    active = route(scores, cut, n, curve)
    assert active.sum().item() == n
    altered = scores.clone()
    altered[:, 13:] *= -99
    assert torch.equal(active[:, :13], route(altered, cut, n, curve)[:, :13])
    out, d, _ = replay(
        m,
        x,
        chunk,
        halt=halt,
        gate=gate,
        threshold=cut,
        target_k=budget,
        feedback=curve,
    )
    assert torch.equal(d, 1 + active.long())
    ref = routed(m, f, halt, active)
    torch.testing.assert_close(ref, out, rtol=0, atol=1e-5)
    assert abs(float(ce(out, y).mean() - ce(ref, y).mean())) <= 1e-5


def test_feedback_validates_and_exhausts_all_paths():
    from dynamic_100m import route

    for table, h in (((0.0, 1.0), 0), ((1.0, 0.0), 1), ((0.0, float("nan")), 3)):
        with pytest.raises(ValueError):
            BudgetFeedback(table, h)
    controller = BudgetFeedback((-0.3, 0.0, 0.3), 2)
    scores = torch.tensor(list(itertools.product([-0.5, 0.1, 0.7], repeat=6)))
    for count in range(7):
        mask = route(scores, 0.0, count, controller)
        assert (mask.sum(1) == count).all()


def test_optional_snapshot_guard(tmp_path):
    from dynamic_data_100m import verify_snapshot

    (tmp_path / "manifest.json").write_text(json.dumps({"shard_tokens": 200000000}))
    path = tmp_path / "fixed.pt"
    state = {
        "section": "8",
        "cursor": 200000000,
        "complete": True,
        "branch": "fixed",
        "metrics": {"tokens": 1600000000},
    }
    torch.save(state, path)
    verify_snapshot(path, tmp_path, 1600000000)
    with pytest.raises(ValueError, match="completed fixed"):
        verify_snapshot(path, tmp_path, 2000000000)
    for change in (
        {"section": "9"},
        {"complete": False},
        {"branch": "dynamic"},
        {"cursor": 12},
        {"metrics": {"tokens": 1}},
    ):
        torch.save({**state, **change}, path)
        with pytest.raises(ValueError, match="completed fixed"):
            verify_snapshot(path, tmp_path, 1600000000)


def test_policy_rejects_invalid_metadata_before_creating_file(example, tmp_path):
    from dynamic_data_100m import save_policy

    m, x, _ = example
    h, g, cut = policy(m, x)
    path = tmp_path / "bad.pt"
    cal = {"position": [0.0] * 4, "thresholds": dict.fromkeys(BUDGETS, cut)}
    for change in (
        {"thresholds": {}},
        {"position": [float("nan")] * 4},
        {"horizon": 5},
        {"horizon": 2, "quantiles": [2.0, 1.0]},
        {"quantiles": [0.0, 1.0]},
    ):
        with pytest.raises(ValueError):
            save_policy(path, {"seq": 4}, h, g, {**cal, **change}, {})
        assert not path.exists()
    h.gain[0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        save_policy(path, {"seq": 4}, h, g, cal, {})
    assert not path.exists()


@pytest.mark.parametrize("bf16", [False, True])
def test_sequential_sample_reports_dtype_drift(example, bf16):
    m, x, _ = example
    h, g, cut = policy(m, x)
    if bf16:
        freq = m.freq
        m.bfloat16()
        m.freq = freq
        h.bfloat16()
    rows = bench.sequential_sample(
        m,
        x[0].numpy(),
        h,
        g,
        {
            "thresholds": dict.fromkeys(BUDGETS, cut),
            "quantiles": torch.linspace(-0.5, 0.5, 65).tolist(),
            "horizon": 12,
        },
    )
    for k, r in rows.items():
        assert r["tokens"] == 36
        assert r["deep"] == (36 if k == "fixed2" else round((float(k) - 1) * 36))
        assert r["matched_absolute_ce_error"] < (0.03 if bf16 else 1e-5)
        if not bf16:
            assert r["depth_changes"] == 0


@pytest.mark.parametrize("h,g", [(4, 4), (8, 2), (16, 4), (4, 1)])
def test_compact_single_query_attention(h, g):
    from dynamic_100m import single_query

    gen = torch.Generator().manual_seed(77)
    q = torch.randn(1, h, 1, 64, generator=gen)
    k, v = torch.randn(2, 1, g, 44, 64, generator=gen).unbind()
    for mask in (None, torch.arange(44)[None, :] < 33):
        expected = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(h // g, 1),
            v.repeat_interleave(h // g, 1),
            attn_mask=mask,
        )
        torch.testing.assert_close(
            single_query(q, k, v, mask), expected, rtol=0, atol=1e-6
        )


@pytest.mark.parametrize("own", [False, True])
def test_static_decode_matches_eager_and_reusable_cache(example, own):
    from dynamic_graph_100m import StaticDecode

    m, x, _ = example
    h, g, cut = policy(m, x, own)
    with pytest.raises(ValueError, match="CUDA"):
        StaticDecode(m, h, g, 32, capture=True)
    plan = StaticDecode(m, h, g, 48, capture=False)
    curve = BudgetFeedback(tuple(torch.linspace(-0.3, 0.3, 51).tolist()), 8)
    for k in (1.3, None, 1.0, 1.5, 2.0, 1.3):
        cfg = (
            {}
            if k is None
            else {
                "halt": h,
                "gate": g,
                "target_k": k,
                "threshold": cut,
                "feedback": curve,
            }
        )
        expected, trace, _ = bench.run_decode(m, x[:, :13], 22, **cfg)
        actual, other, row = bench.run_decode(m, x[:, :13], 22, plan=plan, **cfg)
        assert torch.equal(trace, other)
        assert torch.equal(expected, actual) and row["tokens_per_sec"] > 0
        assert plan.position.item() == 35
    samples = bench.sequential_sample(
        m, x[0].numpy(), h, g, {"thresholds": dict.fromkeys(BUDGETS, cut)}, plan=plan
    )
    for info in samples.values():
        assert info["depth_changes"] == 0
        assert info["matched_absolute_ce_error"] <= 1e-5
        assert info["greedy_changes"] == 0
    too_long = DynamicKV(m, 60)
    with pytest.raises(ValueError, match="Incompatible"):
        plan.reset(too_long, x[:, :1])


def test_private_reader_objective_and_derivative():
    from exact_loop_100m import linear_marginals
    from screen_exact_reader import exact_loss, writer

    score = torch.tensor(
        [[0.9, -0.6, 0.3, 0.2, 0.5, -0.1]], dtype=torch.double, requires_grad=True
    )
    votes = torch.tensor([[True, True, False, True, False, True]])
    public = writer(votes, 2)
    assert public.tolist() == [[False, True, False, False, False, True]]
    lo = torch.tensor([[2.0, 4.0, 3.0, 2.0, 6.0, 2.0]])
    hi = torch.tensor([[1.0, 3.0, 6.0, 0.0, 1.0, 4.0]])
    expected = exact_loss(score, lo, hi, public, 4)
    p = linear_marginals(score[~public].view(1, -1), 2)
    manual = lo.clone().double()
    manual[public] = hi[public].double()
    manual[~public] += p.flatten() * (hi - lo)[~public]
    assert torch.allclose(expected, manual.mean())
    assert torch.autograd.gradcheck(lambda x: exact_loss(x, lo, hi, public, 4), score)
    assert (torch.autograd.grad(expected, score)[0][public] == 0).all()
    with pytest.raises(ValueError):
        exact_loss(score.expand(2, -1), lo, hi, torch.cat((public, ~public)), 4)


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_quality_uses_correct_public_endpoints_and_deployed_route(example, fraction):
    m, x, _ = example
    h, g, cut = policy(m, x)
    cal = {"position": list(range(36)), "thresholds": dict.fromkeys(BUDGETS, cut)}
    summary = evaluate(m, x[0].numpy(), 36, 1, h, g, cal, repeats=0, fraction=fraction)
    seq = bench.sequential_sample(m, x[0].numpy(), h, g, cal, fraction=fraction)
    fixed = ce(m(x[:, :36], k=2), x[:, 1:]).double().mean().item()
    assert summary["k2_ce"] == pytest.approx(fixed, abs=1e-6)
    first = m.first_pass(x[:, :36])
    all_deep = torch.ones_like(x[:, :36], dtype=torch.bool)
    public = (
        ce(routed(m, first, h, all_deep, fraction=fraction), x[:, 1:])
        .double()
        .mean()
        .item()
    )
    for key, row in summary["rows"].items():
        p = row["mean_k"] - 1
        assert row["adapted_L12"] == pytest.approx(
            (1 - p) * summary["adapted_k1_ce"] + p * public, abs=1e-6
        )
        assert row["ce"] == pytest.approx(seq[key]["sequential_ce"], abs=1e-5)
        assert row["minus_fixed2"] == pytest.approx(row["ce"] - fixed, abs=1e-6)
        assert row["minus_L12"] == pytest.approx(
            row["history_effect"] + row["selection_effect"] + row["exit_effect"]
        )


def test_invalid_quality_and_ambiguous_runs():
    for window in ([0] * 9, [5, 6] + [1] * 7, [1] * 11):
        with pytest.raises(ValueError):
            summarize([window], 80, 0)
    with pytest.raises(ValueError, match="Incomplete paired"):
        bench.aggregate([{"policy": "fixed2", "prompt": 0, "repeat": 0}] * 2, 42)


def test_select_one_policy_without_validation_rows():
    from analyze_branch_d import choose

    dev = {
        x: {f"{y}/{k}": 2.0 for y in ("short", "long") for k in BUDGETS}
        for x in ("short", "long")
    }
    conf = {k: dict(v) for k, v in dev.items()}
    dev["short"]["long/1.40"] = 1.8
    conf["long"]["short/1.30"] = 1.7
    choice, means = choose(dev, conf)
    assert choice == "long/short"
    assert means[choice] == pytest.approx(1.95)
    conf["long"]["short/1.30"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        choose(dev, conf)


def test_paired_ablation_agrees_with_primary_evaluation(example):
    from ablate_branch_d import study
    from screen_branch_d import v10_slots

    m, x, _ = example
    h, g, cut = policy(m, x)
    cal = {
        "thresholds": dict.fromkeys(BUDGETS, cut),
        "position": list(range(36)),
        "quantiles": torch.linspace(-1, 1, 65).tolist(),
        "horizon": 16,
    }
    stream = x[0].numpy()
    actual, rows = study(m, stream, h, g, cal, cal["thresholds"])
    reference = evaluate(m, stream, 36, 1, h, g, cal, slot_fn=v10_slots, repeats=0)
    for key in BUDGETS:
        assert rows[key][0][0] == 36
        assert actual[key]["ce"]["all"] == pytest.approx(
            reference["rows"][key]["ce"], abs=1e-6
        )
        assert actual[key]["all_minus_arm"]["all"] == 0


def test_masked_future_storage_cannot_change_static_step(example):
    from dynamic_graph_100m import StaticDecode

    m, x, _ = example
    h, g, cut = policy(m, x)
    plan = StaticDecode(m, h, g, 32, capture=False)
    outputs = []
    for value in (-100.0, 100.0):
        engine = DynamicKV(m, 32, gate=g, halt=h, target_k=1.4, threshold=cut)
        engine.push(x[:, :11])
        plan.reset(engine, x[:, 11:12])
        with torch.inference_mode():
            plan.cache[..., 12:, :].fill_(value)
        a, d = plan.advance(engine)
        outputs.append((a.clone(), d))
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == outputs[1][1]


def test_public_kv_sweep_keeps_the_learned_gain(example):
    from screen_branch_d import confirm

    m, x, _ = example
    h, g, cut = policy(m, x)
    h.gain.fill_(0.6)
    stream = torch.randint(m.config.vocab_size, (513,)).numpy()
    cal = {"thresholds": dict.fromkeys(BUDGETS, cut)}
    result = confirm(m, {"dev": stream}, (h, g, cal), (h, g, cal))
    expected = result["ce"]["short"]["short/1.40"]
    assert result["public_final_140"]["short/1.0"] == pytest.approx(expected, abs=1e-6)
    assert result["public_final_140"]["long/1.0"] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("length", [1, 2, 17])
def test_generation_includes_prompt_prediction_and_exact_steps(example, length):
    from generate_dynamic_100m import generate

    m, x, _ = example
    h, g, cut = policy(m, x)
    cal = {
        "thresholds": dict.fromkeys(BUDGETS, cut),
        "horizon": 8,
        "quantiles": torch.linspace(-0.4, 0.4, 101).tolist(),
    }
    prompt = x[:, :11]
    seq = list(generate(m, prompt, length, h, g, cal, budget="1.40"))
    token, depth = zip(*seq, strict=True)
    assert len(token) == length
    engine = DynamicKV(
        m,
        11,
        halt=h,
        gate=g,
        threshold=cut,
        target_k=1.4,
        feedback=BudgetFeedback.from_calibration(cal),
    )
    logits, d = engine.push(prompt, last_only=True)
    assert torch.equal(token[0], logits.argmax(-1))
    assert torch.equal(depth[0], d[:, -1:])
    if length > 1:
        expected, trace, _ = bench.run_decode(
            m,
            prompt,
            length - 1,
            halt=h,
            gate=g,
            threshold=cut,
            target_k=1.4,
            feedback=BudgetFeedback.from_calibration(cal),
        )
        assert torch.equal(torch.cat(token[1:], 1), expected)
        assert torch.equal(torch.cat(depth[1:], 1), trace)
    early = list(
        generate(m, prompt, 17, h, g, cal, budget="1.40", stop_id=token[0].item())
    )
    assert len(early) == 1
    with pytest.raises(ValueError):
        list(generate(m, prompt, 4, h, g, cal, budget="1.99"))


def test_text_cli_without_training_shards(tmp_path, example):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    import generate_dynamic_100m as generation
    from dynamic_data_100m import save_policy

    m, x, _ = example
    h, g, cut = policy(m, x)
    cal = {"thresholds": dict.fromkeys(BUDGETS, cut), "position": [0.0] * 8}
    vocab = {"<eos>": 0, **{f"word{i}": i for i in range(1, 101)}}
    tok = Tokenizer(WordLevel(vocab, unk_token="<eos>"))
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tokenizer": sha(path), "eos": 0}))
    cp = tmp_path / "body.pt"
    sig = {"config": asdict(m.config), "seq": 8, "data": sha(manifest)}
    torch.save({"signature": sig, "model": m.state_dict()}, cp)
    pt = tmp_path / "policy.pt"
    save_policy(
        pt,
        {"seq": 8, "checkpoint_sha256": sha(cp), "data_sha256": sha(manifest)},
        h,
        g,
        cal,
        {"dtype": "torch.float32"},
    )
    args = [
        "--checkpoint",
        str(cp),
        "--policy",
        str(pt),
        "--data",
        str(tmp_path),
        "--prompt",
        "word7",
        "--tokens",
        "8",
    ]
    ids = generation.main(args)
    assert ids == [
        z.item() for z, _ in generation.generate(m, torch.tensor([[7]]), 8, h, g, cal)
    ]
    path.write_text("{}")
    with pytest.raises(ValueError, match="Tokenizer"):
        generation.main(args)


@pytest.mark.parametrize("fraction,static", [(0.0, False), (0.5, False), (1.0, True)])
def test_full_replay_short_tail_resets_and_control_budgets(example, fraction, static):
    from dynamic_graph_100m import StaticDecode
    from screen_branch_d import v10_slots

    model, x, _ = example
    h, g, cut = policy(model, x)
    cal = {"thresholds": dict.fromkeys(BUDGETS, cut), "position": list(range(17))}
    plan = StaticDecode(model, h, g, 17, capture=False) if static else None
    observed = []
    stream = x[0].numpy()
    replayed = bench.replay_corpus(
        model,
        stream,
        h,
        g,
        cal,
        17,
        plan=plan,
        fraction=fraction,
        slot_fn=v10_slots,
        progress=lambda i, r: observed.append((i, r["fixed2"]["tokens"])),
    )
    assert observed == [(1, 17), (2, 17), (3, 2)]
    dense = evaluate(
        model, stream, 17, 2, h, g, cal, repeats=0, slot_fn=v10_slots, fraction=fraction
    )
    summary = bench.compare_replay(replayed["summary"], dense)
    for key in BUDGETS:
        entry = summary[key]
        assert entry["deep"] == sum(v10_slots(key, n) for _, n in observed)
        assert abs(entry["minus_batched_ce"]) < 1e-5
        assert entry["max_window_matched_ce_error"] < 1e-5
        assert not entry["depth_changes"]
        assert entry["quality_pass"] == dense["rows"][key]["quality_pass"]
        for kind, delta in entry["minus_controls"].items():
            assert delta == pytest.approx(dense["rows"][key]["minus_" + kind], abs=1e-5)
    with pytest.raises(ValueError, match="Incomplete"):
        bench.replay_summary(replayed["rows"][:-1], 36)
    with pytest.raises(ValueError):
        bench.replay_corpus(model, stream[:1], h, g, cal, 17)
    dense["rows"]["1.30"]["deep"] += 1
    with pytest.raises(ValueError, match="budgets differ"):
        bench.compare_replay(summary, dense)


def test_full_replay_drift_can_only_veto_a_dense_win():
    rows = {k: {"quality_pass": True, "speedup_vs_k2": 1.11} for k in BUDGETS}
    groups = {g: {"rows": rows} for g in GROUPS}
    timings = {ctx: {"policies": rows} for ctx in ("128", "512")}
    replay = {g: {k: {"quality_pass": True} for k in BUDGETS} for g in GROUPS}
    replay["classic_phil"]["1.50"]["quality_pass"] = False
    rows["1.30"]["quality_pass"] = False
    output = bench.verdict(groups, timings, True, replay)
    assert output["1.50"]["dense_quality_pass"] and not output["1.50"]["rtx4060ti_pass"]
    assert (
        output["1.30"]["full_replay_quality_pass"]
        and not output["1.30"]["quality_pass"]
    )
    assert output["1.40"]["rtx4060ti_pass"]


@pytest.mark.parametrize("bf16", [False, True])
def test_transfer_components_without_saved_entropy(example, bf16):
    from dynamic_components_100m import arm_names, compare_components

    m, x, _ = example
    h, g, cut = policy(m, x)
    if bf16:
        freq = m.freq
        m.bfloat16()
        m.freq = freq
        h.bfloat16()
    cal = {"thresholds": dict.fromkeys(BUDGETS, cut), "position": list(range(16))}
    stream = x[0].numpy()
    trial, windows = compare_components(m, stream, h, g, cal, 16, 2, draws=0)
    ref = evaluate(m, stream, 16, 2, h, g, cal, repeats=0)
    for k in BUDGETS:
        assert list(trial[k]["ce"]) == list(arm_names("gate", False))
        assert "old_entropy" not in trial[k]["ce"]
        assert trial[k]["ce"]["all"] == pytest.approx(ref["rows"][k]["ce"], abs=1e-5)
        assert trial[k]["ce"]["all_static"] == trial[k]["ce"]["all"]
        assert [r[0] for r in windows[k]] == [16, 16, 4]
        assert all(ci is None for ci in trial[k]["ci95_all_minus_arm"].values())


def test_legacy_ablation_has_no_backbone_side_effects(example, tmp_path):
    from dynamic_components_100m import entropy_reference

    m, x, _ = example
    legacy = tmp_path / "gate.pt"
    save = {
        "checkpoint_sha256": "matched",
        "gate": m.gate.state_dict(),
        "teacher": "entropy",
        "thresholds": dict.fromkeys(BUDGETS, 0.2),
    }
    torch.save(save, legacy)
    h = m.first_pass(x)[1]
    baseline = m.gate_scores(h)
    predict, _ = entropy_reference(m, legacy, "matched")
    assert torch.equal(predict(h), baseline)
    with pytest.raises(ValueError, match="same checkpoint"):
        entropy_reference(m, legacy, "wrong")
    torch.save({**save, "teacher": "delta_ce"}, legacy)
    with pytest.raises(ValueError, match="entropy"):
        entropy_reference(m, legacy, "matched")
    torch.save({**save, "thresholds": {"1.30": float("nan")}}, legacy)
    with pytest.raises(ValueError, match="Nonfinite"):
        entropy_reference(m, legacy, "matched")
    assert torch.equal(m.gate_scores(h), baseline)
