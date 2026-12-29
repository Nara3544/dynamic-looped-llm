"""CPU references. No trained checkpoint, tokenizer download or GPU required."""

import copy
import itertools
import json
import math
from dataclasses import asdict

import pytest
import torch
from torch.nn import functional as F

import causal_diag_100m as diag
import exact_loop_100m as exact
import infer_100m as infer
import speculative_kv_100m as spec
from distill_gate_100m import ce, examples
from model_100m import Config, LoopedLM
from train_section import sha


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(271)
        model = LoopedLM(Config(32, 4, 2, 64, 53)).eval().requires_grad_(False)
        model.inject.weight.add_(0.05 * torch.randn_like(model.inject.weight))
        x = torch.randint(53, (1, 12))
        yield model, x, x.roll(-1, 1)


def force(decoder, token, deep):
    decoder.threshold = -1e6 if deep else 1e6
    return decoder.push(token)[0]


@torch.inference_mode()
def test_b_mixed_against_actual_cache_swaps(tiny):
    model, x, y = tiny
    t = 3
    mask = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]], dtype=torch.bool)
    row = diag.replay(model, model.first_pass(x), y, mask, t)
    decoders = [infer.KVDecoder(model, x.size(1), threshold=0) for _ in range(2)]
    direct = []
    for action, decoder in enumerate(decoders):
        for i in range(t):
            force(decoder, x[:, i : i + 1], mask[0, i])
        direct.append(
            ce(force(decoder, x[:, t : t + 1], action), y[:, t : t + 1]).item()
        )
    assert row["D"] == pytest.approx(direct[0] - direct[1], abs=1e-5)
    for s, c in itertools.product(range(2), repeat=2):
        replay = infer.KVDecoder(model, x.size(1), threshold=0)
        replay.pos = t + 1
        replay.cache[:-1, ..., : t + 1, :] = decoders[s].cache[:-1, ..., : t + 1, :]
        replay.cache[-1, ..., : t + 1, :] = decoders[c].cache[-1, ..., : t + 1, :]
        logits = torch.cat(
            [
                force(replay, x[:, i : i + 1], mask[0, i])
                for i in range(t + 1, x.size(1))
            ],
            1,
        )
        assert row["F"][f"{s}{c}"] == pytest.approx(
            ce(logits, y[:, t + 1 :]).double().sum().item(), abs=1e-5
        )
    assert abs(row["phi_S"]) > 1e-6 and abs(row["phi_C"]) > 1e-6
    assert row["phi_S"] + row["phi_C"] == pytest.approx(row["F"]["00"] - row["F"]["11"])
    mask[:, t + 1 :] = False
    negative = diag.replay(model, model.first_pass(x), y, mask, t)
    assert negative["phi_S"] == negative["interaction"] == 0
    assert abs(negative["phi_C"]) > 1e-6


def test_b_same_budget_endpoints_and_forced_tail(tiny):
    model, x, y = tiny
    first = model.first_pass(x)
    scores = model.gate_scores(first[1])
    threshold = scores.mean().item()
    active = infer.quota(scores, threshold, 5, x.size(1))
    for t in range(x.size(1)):
        row = diag.intervention(model, first, y, scores, threshold, active, t)
        if row["exchange"] is None:
            assert row["remaining"] in (0, x.size(1) - t)
            assert row["Y"] is row["Omega"] is None
            continue
        j = row["exchange"]
        assert j > t
        sums = []
        for action in (False, True):
            route = active.clone()
            route[:, t] = action
            route[:, j] = not action
            assert int(route.sum()) == 5
            sums.append(ce(model.routed_head(*first, route), y).double().sum().item())
        assert row["Y"] == pytest.approx(sums[0] - sums[1], abs=1e-6)
        for r in (row, row["u1"]):
            assert row["Y"] == pytest.approx(
                r["D"] + r["phi_S"] + r["phi_C"] - r["Omega"], abs=1e-6
            )


def test_b_lottery_tail_and_multidepth(tiny):
    model, x, _ = tiny
    stream = x[0].numpy()
    report = diag.diagnose(model, stream, 5, 1.3, 0.0, samples=0)
    # Windows of lengths 5,5,2 use 2,2,1 deep slots, not 30% globally.
    assert report["counts"] == [7, 5]
    losses = [
        sum(
            ce(model(a, k=k), b).double().sum().item()
            for a, b in examples(model, stream, 5)
        )
        / 12
        for k in (1, 2)
    ]
    assert report["L_hist"] == pytest.approx((7 * losses[0] + 5 * losses[1]) / 12)
    assert report["L12"] == pytest.approx(report["L_hist"])
    other = diag.window_lotteries([5, 3, 4, 6], [6, 2, 1, 1], 4)
    assert other["L_hist"] == pytest.approx(4.6)
    assert other["L12"] == pytest.approx(3.6)


def enumerate_paths(exits, y, total, method):
    """Independent path probabilities, with a literal §12.4 rounding tree."""
    candidates = (~exits.writes[0]).nonzero().flatten().tolist()
    scores = exits.scores[0, candidates]
    length = len(candidates)
    slots = total - int(exits.writes.sum())
    zero = scores.sum() * 0
    marginal = []
    if method == "linear":
        left = slots + zero
        for t, score in enumerate(scores):
            n = length - t
            lo = max(0.0, left - n + 1)
            hi = min(1.0, left)
            if n == 1:
                x = left
            elif hi == lo:
                x = lo + zero
            else:
                # Literal centered formula, independent of the production shift.
                prior = (left / n - lo) / (hi - lo)
                x = lo + (hi - lo) * torch.sigmoid(score + torch.logit(prior))
            marginal.append(x)
            left = left - x
    mass, expected = zero, zero
    for path in itertools.combinations(range(length), slots):
        weight = zero + 1
        spent = 0
        real = zero
        private = torch.zeros_like(exits.writes)
        for t, score in enumerate(scores):
            n = length - t
            b = slots - spent
            if b in (0, n):
                q = int(b > 0) + zero
            elif method == "dp":
                q = torch.sigmoid(score + math.log(b / (n - b)))
            else:
                r = real - real.floor()
                lower = spent == real.floor()
                if r + marginal[t] <= 1:
                    q = marginal[t] / (1 - r) if lower else zero
                else:
                    q = 1 + zero if lower else (r + marginal[t] - 1) / r
            if method == "linear":
                real = real + marginal[t]
            weight = weight * (q if t in path else 1 - q)
            spent += int(t in path)
            private[0, candidates[t]] = t in path
        mass = mass + weight
        logits = exits.select(private)
        expected = expected + weight * F.cross_entropy(logits[0], y[0])
    torch.testing.assert_close(mass, zero + 1, rtol=0, atol=1e-12)
    return expected


@pytest.mark.parametrize("method", ["dp", "linear"])
@pytest.mark.parametrize(
    "writers,total",
    [
        ((), 3),
        ((1, 5), 4),
        ((), 0),
        ((), 8),
        ((0, 2), 3),
        ((0, 1, 2, 3, 4, 5, 6, 7), 8),
    ],
)
def test_all_paths_ce_and_gradients(tiny, method, writers, total):
    model, x, y = tiny
    model.double()
    model.inject.requires_grad_(True)
    net = exact.ExactLoopLM(model)
    write = torch.zeros((1, 8), dtype=torch.bool)
    write[0, list(writers)] = True
    exits = net(x[:, :8], writes=write)
    actual = exact.expected_ce(exits, y[:, :8], total, method)
    expected = enumerate_paths(exits, y[:, :8], total, method)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    params = [*net.reader.parameters(), model.inject.weight]
    g1 = torch.autograd.grad(actual, params, retain_graph=True)
    g2 = torch.autograd.grad(expected, params)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-9)
    if len(writers) < total < 8:
        assert g1[1].abs().sum() > 0 and g1[-1].abs().sum() > 0


@pytest.mark.parametrize("writers", [(), (1, 4), (0, 1, 2, 3, 4, 5)])
@torch.inference_mode()
def test_public_memory_and_private_reads_vs_serial(tiny, writers):
    model, x, _ = tiny
    x = x[:, :6]
    write = torch.zeros_like(x, dtype=torch.bool)
    write[0, list(writers)] = True
    net = exact.ExactLoopLM(model)
    exits = net(x, writes=write)
    base = model.routed_head(*model.first_pass(x), write)
    torch.testing.assert_close(exits.shallow, base, rtol=0, atol=1e-5)
    for choices in itertools.combinations(
        (~write[0]).nonzero().flatten().tolist(), min(2, 6 - len(writers))
    ):
        private = torch.zeros_like(write)
        private[0, list(choices)] = True
        decoder = infer.KVDecoder(model, 6, threshold=0)
        outputs = []
        for t, token in enumerate(x.split(1, 1)):
            outputs.append(force(decoder, token, write[0, t] or private[0, t]))
            if private[0, t]:
                # Discard this read's KV, replacing all public writes by a stop.
                decoder.pos -= 1
                force(decoder, token, False)
        torch.testing.assert_close(
            exits.select(private), torch.cat(outputs, 1), atol=1e-5, rtol=0
        )
        for slot, kv in enumerate(exits.public, 5):
            torch.testing.assert_close(
                torch.stack(kv), decoder.cache[slot], atol=1e-5, rtol=0
            )


def test_conditional_batched_causality_and_rounding(tiny):
    model, x, _ = tiny
    net = exact.ExactLoopLM(model)
    batch = x.repeat(2, 1)
    batch[1, 6:] = 0
    out = net(batch, write_slots=3)
    assert (out.writes.sum(1) == 3).all()
    for t in (out.scores, out.shallow, out.deep, out.writes):
        torch.testing.assert_close(t[0, :6], t[1, :6], atol=1e-6, rtol=0)
    for method in ("dp", "linear"):
        p = exact.read_plan(out, 7, method)
        torch.testing.assert_close(p[0, :3], p[1, :3])
        torch.testing.assert_close(p.sum(1), p.new_full((2,), 4))
    for slots in (0, 1, 5, 8, 9):
        scores = torch.randn(128, 9, dtype=torch.double) * 5
        x = exact.linear_marginals(scores, slots)
        reads = exact.round_reads(x, slots)
        assert (reads.sum(1) == slots).all()
        assert ((reads.double() - x).cumsum(1).abs() < 1 + 1e-10).all()
    with pytest.raises(ValueError):
        exact.read_plan(out, 2)
    with pytest.raises(ValueError):
        exact.read_plan(out, 13)


def trace(stream):
    return tuple(torch.cat(z, 1) for z in zip(*stream))


@pytest.mark.parametrize("target", [None, 1.0, 1.3, 1.6, 2.0])
@pytest.mark.parametrize("cap", [1, 2, 4])
def test_spec_greedy(tiny, target, cap):
    model, x, _ = tiny
    threshold = model.gate_scores(model.first_pass(x)[1]).mean().item()
    policy = {"threshold": threshold, "target_k": target}
    for prompt in (x[:, :1], x[:, :7], x[:, 2:]):
        serial = trace(infer.generate(model, prompt, 13, **policy))
        actual = trace(spec.generate(model, prompt, 13, width=5, budget=cap, **policy))
        assert all(torch.equal(a, b) for a, b in zip(actual, serial))


@pytest.mark.parametrize("break_at", [None, 1, 3])
@torch.inference_mode()
def test_spec_acceptance_rollback_all_slots(tiny, break_at):
    model, x, _ = tiny
    prompt = x[:, :4]
    policy = {"threshold": 0.0, "target_k": 1.6}
    ids, depths = trace(infer.generate(model, prompt, 12, **policy))
    serial, trial = (
        cls(model, 15, **policy) for cls in (infer.KVDecoder, spec.SpeculativeKV)
    )
    for decoder in (serial, trial):
        decoder.begin_window(4)
        decoder.push(prompt)
        decoder.begin_window(11)
    start = 0
    while start < 11:
        candidates = ids[:, start : start + 7].clone()
        if start == 0 and break_at:
            candidates[0, break_at] = (candidates[0, break_at] + 1) % 53
        # Include a partial final window and a deep cap after first verification.
        cap = 7 if not start else 2
        logits, d = trial.verify(candidates, cap)
        n = d.size(1)
        if start == 0:
            assert n == (break_at or 7)
        ref = torch.cat(
            [serial.push(z)[0] for z in ids[:, start : start + n].split(1, 1)], 1
        )
        torch.testing.assert_close(logits, ref, rtol=0, atol=1e-5)
        assert torch.equal(logits.argmax(-1), ids[:, start + 1 : start + 1 + n])
        assert torch.equal(d, depths[:, start + 1 : start + 1 + n])
        assert serial.pos == trial.pos and serial.remaining == trial.remaining
        torch.testing.assert_close(
            trial.cache[..., : trial.pos, :],
            serial.cache[..., : serial.pos, :],
            atol=1e-5,
            rtol=0,
        )
        start += n
    assert trial.pos == 15 and trial.remaining == 0
    with pytest.raises(ValueError):
        trial.verify(ids, 1)


def test_spec_physical_work_and_eos(tiny, monkeypatch):
    model, x, _ = tiny
    calls = []
    for layer in (model.blocks[0].up, model.inject, model.blocks[-1].up):
        layer.register_forward_hook(lambda _, args, out: calls.append(args[0].size(1)))
    votes = torch.tensor([[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    monkeypatch.setattr(model, "gate_scores", lambda h: votes)
    decoder = spec.SpeculativeKV(model, 8, threshold=0.5)
    decoder.verify(x[:, :8], 2)
    assert calls == [8, 2, 6]
    assert decoder.last_stats["limited"] == 1
    monkeypatch.undo()
    prompt = x[:, :3]
    tokens, _ = trace(infer.generate(model, prompt, 8))
    eos = tokens[0, 1].item()
    trial = spec.SpeculativeKV(model, 10)
    trial.push(prompt)
    logits, _ = trial.verify(tokens[:, :7], 7, eos=eos)
    assert logits.size(1) == 1 and trial.pos == 4
    assert len(list(spec.generate(model, prompt, 8, eos=tokens[0, 0].item()))) == 1


def save_checkpoint(tmp_path, model, manifest_hash):
    checkpoint = tmp_path / "latest.pt"
    torch.save(
        {
            "signature": {
                "variant": "looped",
                "config": asdict(model.config),
                "seq": 5,
                "data": manifest_hash,
            },
            "model": model.state_dict(),
            "metrics": {"tokens": 800_000_000},
        },
        checkpoint,
    )
    return checkpoint


def test_b_c_cli_and_guards(tiny, tmp_path, capsys):
    model, x, _ = tiny
    split = tmp_path / "val_general.bin"
    x.numpy().astype("<u2").tofile(split)
    meta = {"validation": {"general": {"tokens": x.numel(), "sha256": sha(split)}}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(meta))
    path = save_checkpoint(tmp_path, model, sha(manifest))
    gate = tmp_path / "gate.pt"
    state = {
        "gate": model.gate.state_dict(),
        "thresholds": {"1.60": 0.0},
        "checkpoint_sha256": sha(path),
    }
    torch.save(state, gate)
    args = ["--data", str(tmp_path), "--checkpoint", str(path), "--gate", str(gate)]
    result = diag.main([*args, "--out", str(tmp_path)])
    assert json.loads((tmp_path / "causal.json").read_text()) == result
    assert (
        len(result["interventions"]) == 12
        and "φS" in (tmp_path / "causal.md").read_text()
    )
    capsys.readouterr()
    spec.main(
        [
            *args,
            "--ctx",
            "4",
            "--steps",
            "6",
            "--width",
            "4",
            "--caps",
            "1",
            "2",
            "--repeats",
            "2",
        ]
    )
    bench = json.loads(capsys.readouterr().out)
    assert len(bench["rows"]) == 16
    for row in bench["rows"]:
        assert row["physical_k"] >= row["mean_k"] - 1e-12
        assert row["final"] - row["rejected"] == 6
    state["checkpoint_sha256"] = "bad"
    torch.save(state, gate)
    with pytest.raises(ValueError, match="Gate"):
        diag.main([*args, "--out", str(tmp_path)])
    split.write_bytes(b"")
    with pytest.raises(ValueError, match="Corrupt"):
        diag.main([*args[:-2], "--threshold", "0", "--out", str(tmp_path)])


def test_real_width_frozen_checkpoint_step_and_inference(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(119)
        model = LoopedLM().eval().requires_grad_(False)
        x = torch.randint(model.config.vocab_size, (1, 7))
        reference = model(x, k=2)
        path = save_checkpoint(tmp_path, model, "fixture")
        digest = sha(path)
        del model
        net = exact.ExactLoopLM.from_checkpoint(path)
        assert torch.equal(net.model(x, k=2), reference)
        before = net.reader[-1].weight.detach().clone()
        optimizer = torch.optim.AdamW(
            net.reader.parameters(), lr=1e-3, weight_decay=0.0
        )
        loss = exact.train_step(net, optimizer, x, x.roll(-1, 1), 4, write_slots=2)
        assert torch.isfinite(loss) and not torch.equal(before, net.reader[-1].weight)
        assert torch.equal(net.model(x, k=2), reference)
        logits, actions = net.sample(x, 4, write_slots=2)
        assert torch.isfinite(
            logits
        ).all() and actions.flatten().bincount().tolist() == [3, 2, 2]
        assert sha(path) == digest
        policy = {"threshold": 0.0, "target_k": 1.6}
        serial = trace(infer.generate(net.model, x, 5, **policy))
        trial = trace(spec.generate(net.model, x, 5, width=4, budget=1, **policy))
        assert all(torch.equal(a, b) for a, b in zip(serial, trial))


def test_b_teacher_and_conditional_oracle(tiny):
    model, x, y = tiny
    net = exact.ExactLoopLM(model)
    x, y = x[:, :6], y[:, :6]
    first = model.first_pass(x)
    scores = model.gate_scores(first[1])
    active = infer.quota(scores, 0.0, 2, 6)
    rows = [diag.intervention(model, first, y, scores, 0.0, active, t) for t in (0, 1)]
    loss = net.writer_loss(x, rows)
    loss.backward()
    assert net.writer[-1].weight.grad.abs().sum() > 0
    assert all(
        p.grad is None
        for p in itertools.chain(net.reader.parameters(), model.parameters())
    )
    exits = net(x, write_slots=2)
    assert torch.equal(active, exits.writes)
    choices = (~active[0]).nonzero().flatten().tolist()
    for total in range(2, 7):
        values = []
        for path in itertools.combinations(choices, total - 2):
            private = torch.zeros_like(active)
            private[0, list(path)] = True
            values.append(F.cross_entropy(exits.select(private)[0], y[0]).item())
        assert exact.oracle_ce(exits, y, total).item() == pytest.approx(
            min(values), abs=1e-6
        )


@pytest.mark.parametrize("total", [0, 1])
def test_singleton_budget_noop(tiny, total):
    model, x, y = tiny
    net = exact.ExactLoopLM(model)
    opt = torch.optim.SGD(net.reader.parameters(), lr=0.01)
    loss = exact.train_step(net, opt, x[:, :1], y[:, :1], total)
    assert torch.isfinite(loss)
    assert all(p.grad.abs().sum() == 0 for p in net.reader.parameters())


@pytest.mark.parametrize("length", [4, 512])
def test_linear_zero_scores_boundary_gradient(length):
    scores = torch.zeros(1, length, dtype=torch.double, requires_grad=True)

    def policy(z):
        return exact.linear_marginals(z, length // 2)

    # At n=2, b=1 both endpoint equalities hold. A perturbation of the
    # preceding vote changes the remaining mass by -1/4 and x by half that.
    grad = torch.autograd.grad(policy(scores)[0, -2], scores)[0]
    delta = torch.zeros_like(scores)
    delta[0, -3] = 1e-6
    fd = (policy(scores + delta) - policy(scores - delta)) / 2e-6
    assert grad[0, -3].item() == pytest.approx(-0.125, abs=1e-12)
    torch.testing.assert_close(grad[0, -3], fd[0, -2], rtol=0, atol=1e-9)
    assert torch.autograd.gradcheck(policy, scores, fast_mode=length > 4)


@pytest.mark.parametrize("amp", [False, True])
@torch.no_grad()
def test_bf16_writer_reader_and_routed_equivalence(tiny, amp):
    model, _, _ = tiny
    if not amp:
        # Match inference_model's BF16 backbone with original FP32 gate/RoPE.
        backbone = copy.deepcopy(model).bfloat16()
        backbone.gate, backbone.freq = model.gate, model.freq
        model = backbone
    net = exact.ExactLoopLM(model)
    x = torch.randint(53, (2, 256))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        first = model.first_pass(x)
        scores = model.gate_scores(first[1])
        threshold = scores[0, 0].item()  # equality must count as a no vote
        writes = infer.quota(scores, threshold, 128, x.size(1))
        ref = model.routed_head(*first, writes)
        out = net(x, write_slots=128, threshold=threshold)
        assert out.scores.dtype == torch.float32
        assert torch.equal(scores, out.scores) and torch.equal(writes, out.writes)
        selected = out.select(torch.zeros_like(writes))
        assert torch.equal(selected, ref) and torch.equal(out.shallow, ref)
        assert torch.equal(selected.argmax(-1), ref.argmax(-1))
        sampled, actions = net.sample(x, 128, write_slots=128, threshold=threshold)
        assert torch.equal(sampled, ref) and torch.equal(actions, 2 * writes.long())


@torch.no_grad()
def test_private_bf16_attention_against_fp32_prefixes(tiny, monkeypatch):
    model, x, _ = tiny
    block = model.blocks[1]
    current, shallow = (torch.randn(1, 12, 32) for _ in range(2))
    rope = model.rope(x)
    write = (torch.arange(12) % 3 == 1)[None, None, :, None]
    # Inspect the attention output before the residual projection.
    monkeypatch.setattr(block, "finish", lambda _, att: att)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        att, (k, v) = exact._read(block, current, shallow, write, rope)
        q, sk, sv = (
            block.qkv(block.pre(current))
            .view(1, 12, -1, block.s)
            .transpose(1, 2)
            .split([block.h, block.k, block.k], 1)
        )
    q, sk = exact.rotate(q, rope), exact.rotate(sk, rope)
    for t in range(12):
        if write[0, 0, t, 0]:
            continue
        # Build each private diagonal literally and run native FP32 attention.
        keys, values = (
            torch.cat((public[:, :, :t], private[:, :, t : t + 1]), 2)
            .repeat_interleave(block.h // block.k, 1)
            .float()
            for public, private in ((k, sk), (v, sv))
        )
        ref = F.scaled_dot_product_attention(q[:, :, t : t + 1].float(), keys, values)
        assert torch.equal(att[:, :, t : t + 1], ref.bfloat16())


@pytest.mark.parametrize("method", ["linear", "dp"])
@pytest.mark.parametrize("writes,total", [(0, 0), (3, 3), (3, 12), (12, 12)])
def test_forced_reader_keeps_adamw_state(tiny, method, writes, total):
    model, x, y = tiny
    net = exact.ExactLoopLM(model)
    params = list(net.reader.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0.1)
    exact.train_step(net, optimizer, x, y, 6, method=method)
    assert any(optimizer.state[p]["exp_avg"].abs().sum() > 0 for p in params)
    before = [p.detach().clone() for p in params]
    state = [{k: v.clone() for k, v in optimizer.state[p].items()} for p in params]
    loss = exact.train_step(
        net, optimizer, x, y, total, method=method, write_slots=writes
    )
    assert torch.isfinite(loss)
    for p, old, buffers in zip(params, before, state):
        assert torch.equal(p, old)
        for key, value in buffers.items():
            assert torch.equal(optimizer.state[p][key], value)


@torch.inference_mode()
def test_fixed_cap_contiguous_work_and_rollback(tiny, monkeypatch):
    model, x, _ = tiny
    prompt = x[:, :3]
    ids, _ = trace(infer.generate(model, prompt, 9))
    trial, serial = spec.SpeculativeKV(model, 11), infer.KVDecoder(model, 11)
    for decoder in (trial, serial):
        decoder.push(prompt)

    def forbidden(*args, **kwargs):
        pytest.fail("Fixed K=2 must not compact or score candidate rows")

    monkeypatch.setattr(torch.Tensor, "nonzero", forbidden)
    monkeypatch.setattr(model, "gate_scores", forbidden)
    calls = []
    block = trial._block

    def contiguous(layer, slot, h, rope, end, index, mask):
        assert isinstance(index, slice)
        calls.append(h.size(1))
        return block(layer, slot, h, rope, end, index, mask)

    monkeypatch.setattr(trial, "_block", contiguous)
    for start, accepted in [(0, 1), (1, 3), (4, 3), (7, 1)]:
        draft = ids[:, start : start + 7].clone()
        if not start:
            draft[0, 1] = (draft[0, 1] + 1) % 53
        calls.clear()
        logits, depths = trial.verify(draft, 3)
        v = min(8 - start, 3)
        assert calls == [v] * 10
        assert trial.last_stats == {
            "rounds": 1,
            "first": v,
            "second": v,
            "final": v,
            "limited": int(v < min(draft.size(1), 8 - start)),
            "rejected": v - accepted,
        }
        ref, expected = serial.push(ids[:, start : start + accepted])
        torch.testing.assert_close(logits, ref, rtol=0, atol=1e-5)
        assert torch.equal(depths, expected) and trial.pos == serial.pos
        torch.testing.assert_close(
            trial.cache[..., : trial.pos, :],
            serial.cache[..., : serial.pos, :],
            rtol=0,
            atol=1e-5,
        )


def test_b_interior_inverse_probability_means(tiny):
    model, x, _ = tiny
    stream = x[0].numpy()

    # All votes yes. Windows 5,5,2 have 2,2,1 interior points.
    def report(samples):
        return diag.diagnose(model, stream, 5, 1.4, -1e6, samples=samples)

    census = report(None)
    interior = [r for r in census["interventions"] if r["Y"] is not None]
    assert len(interior) == census["interior_count"] == 5
    assert all(
        r["weight"] == float(r["Y"] is not None) for r in census["interventions"]
    )
    sample = report(1)
    rows = sample["interventions"]
    assert sample["sampled_count"] == 3 and sample["interior_count"] == 5
    assert [r["weight"] for r in rows] == [2, 2, 1]
    assert "全内点平均" in diag.markdown(dict(sample, group="general"))
    for key, mean in sample["interior_mean"].items():
        assert mean == pytest.approx(
            (2 * rows[0][key] + 2 * rows[1][key] + rows[2][key]) / 5
        )
        assert census["interior_mean"][key] == pytest.approx(
            sum(r[key] for r in interior) / 5
        )
    assert report(8)["interior_mean"] == pytest.approx(census["interior_mean"])
    for empty in (report(0), diag.diagnose(model, stream, 5, 1.0, 0, samples=1)):
        assert empty["sampled_count"] == 0
        assert all(value is None for value in empty["interior_mean"].values())
