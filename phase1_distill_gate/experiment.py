"""Frozen V8 final C. Rank 0 trains students, rank 1 scores teachers and controls."""

import json, math, os, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from phase1_lm_gate import core
from phase1_lm_gate.experiment import (
    DATA,
    split,
    batches,
    amp,
    evaluate,
    controls,
    frozen,
)
from phase1_rezero import evaluate as ev
from phase1_rezero.model import load, step
from phase1_rezero.verdict import BUDGETS, DOMAINS
from phase1_finishing.prepare import sha

ROOT = Path("phase1_distill_gate")
V8 = Path("phase1_rezero/results.json")
V8_SHA = "60af0f2435afc9003a1e37c419e7d107d5b9186f26e3556cb7b6326e70f6d90f"
TEACHERS = ("margin", "entropy")
STUDENTS = {f"{arch}_{t}": t for t in TEACHERS for arch in ("linear", "mlp")}
EPOCHS = 6


def gate(name, d=512):
    assert name in STUDENTS
    layers = [nn.RMSNorm(d, eps=1e-6)]
    if name.startswith("mlp"):
        layers.extend([nn.Linear(d, 64), nn.SiLU()])
        d = 64
    return nn.Sequential(*layers, nn.Linear(d, 1))


@torch.no_grad()
def targets(logits):
    lp = logits.float().log_softmax(-1)
    top = logits.float().topk(2).values
    return dict(margin=top[..., 1] - top[..., 0], entropy=-(lp.exp() * lp).sum(-1))


@torch.no_grad()
def first(m, x):
    base, rope = core.start(m, x)
    return base, rope, m.loop(base, base, rope, 0)


@torch.no_grad()
def score(m, h, rope, policy):
    if isinstance(policy, str):
        return targets(core.readout(m, h, rope))[policy]
    with torch.autocast(h.device.type, enabled=False):
        return policy(h.float()).squeeze(-1)


def route(s, q, th):
    width = s.shape[1]
    eligible = torch.ones_like(s, dtype=torch.bool)
    d = torch.ones_like(s, dtype=torch.long)
    total = width
    for n, cut in zip(ev.tail_limits(q, width), th):
        eligible = core.quota(s > cut, eligible, n, total)
        d += eligible.long()
        total = n
    return d


def calibrate(s, q):
    assert s.shape[1] == 512
    cuts = []
    for i, n in enumerate(q):
        eligible = route(s, q, cuts) == i + 1
        total = q[i - 1] if i else 512
        cuts.append(torch.quantile(s[eligible], 1 - n / total).item())
    return cuts


@torch.no_grad()
def forward(m, x, policy, q, th):
    base, rope, h = first(m, x)
    s = score(m, h, rope, policy)
    d = route(s, q, th)
    for i in range(1, 4):
        h = step(m, h, base, rope, i, d > i)
    return core.readout(m, h, rope), d, s


@torch.no_grad()
def prefix(m, x, policy, q, th):
    n = x.shape[1] // 2
    z = x.clone()
    z[:, n:] = (z[:, n:] + 19) % m.config.vocab_size
    a = forward(m, x, policy, q, th)
    b = forward(m, z, policy, q, th)
    assert all(torch.equal(u[:, :n], v[:, :n]) for u, v in zip(a, b))
    return dict(prefix=n, logit_error=0, depth_changes=0, score_changes=0)


@torch.no_grad()
def evaluate_gate(m, z, policy, q, th):
    hist = torch.zeros(5, device="cuda", dtype=torch.long)
    loss = torch.zeros((), device="cuda", dtype=torch.double)
    for x, y in batches(z, 4):
        with amp():
            logits, d, _ = forward(m, x, policy, q, th)
            loss += core.ce(logits, y).double().sum()
            hist += torch.bincount(d.flatten(), minlength=5)
            del logits
    counts = hist.tolist()[1:]
    n = sum(counts)
    assert n == len(z) - 1
    ce = loss.item() / n
    return dict(
        n=n,
        ce=ce,
        ppl=math.exp(ce),
        mean_k=sum(i * c for i, c in enumerate(counts, 1)) / n,
        counts=counts,
    )


@torch.no_grad()
def features(m, train):
    n = len(train) - 1
    H = torch.empty(n, 512, dtype=torch.float16, device="cuda")
    Y = {t: torch.empty(n, device="cuda") for t in TEACHERS}
    offset = 0
    for x, _ in batches(train):
        with amp():
            _, rope, h = first(m, x)
            labels = targets(core.readout(m, h, rope))
        sl = slice(offset, offset + x.numel())
        H[sl] = h.flatten(0, 1)
        for t, y in labels.items():
            Y[t][sl] = y.flatten()
        offset += x.numel()
    assert offset == n
    Y["margin"] = -torch.log1p(-Y["margin"])
    for t, y in Y.items():
        Y[t] = (y - y.mean()) / y.std()
    return H, Y


def fit(m, train):
    H, Y = features(m, train)
    gates = nn.ModuleDict({k: gate(k) for k in STUDENTS}).cuda()
    opt = torch.optim.AdamW(gates.parameters(), lr=0.003, weight_decay=0.01)
    bs = 4096
    stats = []
    for e in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.003 * (
            0.1 + 0.9 * (1 + math.cos(math.pi * e / (EPOCHS - 1))) / 2
        )
        losses = torch.zeros(len(gates), device=H.device)
        for ix in torch.randperm(len(H), device=H.device).split(bs):
            h = H[ix].float()
            opt.zero_grad(set_to_none=True)
            loss = torch.stack(
                [
                    (g(h).squeeze(-1) - Y[STUDENTS[k]][ix]).square().mean()
                    for k, g in gates.items()
                ]
            )
            loss.sum().backward()
            opt.step()
            losses += loss.detach() * len(ix)
        stats.append(dict(zip(gates, (losses / len(H)).tolist())))
        print("TRAIN9", e + 1, stats[-1], flush=True)
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    return gates.eval().requires_grad_(False), dict(
        tokens=len(H),
        batch=bs,
        epochs=EPOCHS,
        mse=stats,
        params={k: sum(p.numel() for p in g.parameters()) for k, g in gates.items()},
    )


def dataset(v8):
    files = v8["training"]["data"]["files"]
    assert all(sha(DATA / k) == v for k, v in files.items())

    def arr(name):
        return np.memmap(DATA / (name + ".bin"), mode="r", dtype="<u2")

    val = {s: arr("val_" + s) for s in DOMAINS}
    train, cal = split(arr("train"), val)
    return train, cal, val


def main():
    start = time.monotonic()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(42)
    assert torch.cuda.device_count() == 2 and "T4" in torch.cuda.get_device_name(rank)
    assert sha(V8) == V8_SHA
    v8 = ev.read(V8)
    train, cal, val = dataset(v8)
    ref = v8["final"]
    for b in "AC":
        assert sha(Path(ref[b]["path"])) == ref[b]["sha256"]
    m = load(Path(ref["C"]["path"]), 4, "cuda").requires_grad_(False)
    assert m.alpha.tolist() == ref["C"]["audit"]["alpha"] and not m.training
    rows, cuts, checks = {}, {}, {}
    obj = dict(
        rows=rows, cuts=cuts, prefix=checks, gpu=torch.cuda.get_device_name(rank)
    )
    if rank == 0:
        policies, obj["fit"] = fit(m, train)
    else:
        policies = {t: t for t in TEACHERS}
        for b, net in [("A", frozen("A")), ("C", m)]:
            rows[b + "2"] = {s: evaluate(net, z, 2) for s, z in val.items()}
    x, _ = next(batches(cal, 2))
    for name, policy in policies.items():
        with amp():
            scores = torch.cat(
                [
                    score(m, h, r, policy)
                    for u, _ in batches(cal)
                    for _, r, h in [first(m, u)]
                ]
            )
        cuts[name] = {}
        checks[name] = {}
        for budget, q in BUDGETS.items():
            th = calibrate(scores, q)
            cuts[name][budget] = th
            with amp():
                checks[name][budget] = prefix(m, x, policy, q, th)
            tag = name + "_" + budget
            rows[tag] = {s: evaluate_gate(m, z, policy, q, th) for s, z in val.items()}
            print(
                "SCORE9",
                tag,
                *[round(r["ce"], 6) for r in rows[tag].values()],
                flush=True,
            )
    if rank == 1:
        with patch.object(core, "step", step):
            gains = ev.gain_table(m, cal)
            for budget, q in BUDGETS.items():
                th = cuts["margin"][budget]
                pos, patterns = controls(m, cal, q, th)
                for method in ["position", "shuffle"]:
                    rows[method + "_" + budget] = {
                        s: ev.score_pair(m, z, method, q, th, gains, pos, patterns)[1]
                        for s, z in val.items()
                    }
                print("CONTROL9", budget, flush=True)
    else:
        for name, g in policies.items():
            path = ROOT / (name + ".pt")
            torch.save(
                dict(
                    state=g.state_dict(),
                    name=name,
                    thresholds=cuts[name],
                    budgets=BUDGETS,
                    backbone_sha256=ref["C"]["sha256"],
                ),
                path,
            )
            saved = torch.load(path, map_location="cpu", weights_only=True)
            reloaded = gate(name)
            reloaded.load_state_dict(saved["state"], strict=True)
            assert all(
                torch.equal(a.cpu(), b)
                for a, b in zip(g.parameters(), reloaded.parameters(), strict=True)
            )
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    obj.update(
        seconds=time.monotonic() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    (ROOT / f"{rank}.json").write_text(json.dumps(obj, allow_nan=False))
    print("END9", rank, obj["seconds"], flush=True)


def verdict(rows):
    out = {}
    for name, t in STUDENTS.items():
        delta = {}
        for b in BUDGETS:
            delta[b] = {}
            for s, r in rows[name + "_" + b].items():
                delta[b][s] = {
                    k: r["ce"] - rows[key][s]["ce"]
                    for k, key in [
                        ("teacher", t + "_" + b),
                        ("A", "A2"),
                        ("position", "position_" + b),
                        ("shuffle", "shuffle_" + b),
                        ("margin", "margin_" + b),
                    ]
                }
        allrows = [r for dom in delta.values() for r in dom.values()]
        tests = [
            max(r["teacher"] for r in allrows) <= 0.005,
            max(r["A"] for r in delta["1.98"].values()) <= 0.020,
            max(max(r["position"], r["shuffle"]) for r in allrows) < 0,
        ]
        out[name] = dict(
            delta=delta,
            tests=tests,
            passed=all(tests),
            vs_v8_margin=max(r["margin"] for r in allrows) <= 0.005,
        )
    return out


def validate(obj):
    v8 = ev.read(V8)["final"]
    refs = {"A2": v8["A"]["rows"]["2"], "C2": v8["C"]["rows"]["2"], **v8["C"]["strict"]}
    assert set(obj["rows"]) == set(refs) | {
        p + "_" + b for p in [*STUDENTS, "entropy"] for b in BUDGETS
    }
    for key, row in obj["rows"].items():
        assert row.keys() == DOMAINS.keys()
        for s, r in row.items():
            n = DOMAINS[s]
            assert n == sum(r["counts"]) == r["n"] and min(r["counts"]) >= 0
            assert math.isclose(math.exp(r["ce"]), r["ppl"], rel_tol=1e-12)
            assert r["mean_k"] == sum(i * c for i, c in enumerate(r["counts"], 1)) / n
            if key in refs:
                assert abs(r["ce"] - refs[key][s]["ce"]) < 1e-4, (key, s, r)
            counts = refs[
                key if key in ("A2", "C2") else "margin_" + key.split("_")[-1]
            ][s]["counts"]
            assert counts == r["counts"]
    for p in [*STUDENTS, *TEACHERS]:
        for b in BUDGETS:
            assert obj["prefix"][p][b] == dict(
                prefix=256, logit_error=0, depth_changes=0, score_changes=0
            )
            assert len(obj["cuts"][p][b]) == 3
    assert obj["verdict"] == verdict(obj["rows"])


def combine():
    a, b = [ev.read(ROOT / f"{i}.json") for i in range(2)]
    v8 = ev.read(V8)
    obj = {k: {**a.pop(k), **b.pop(k)} for k in ["rows", "prefix", "cuts"]}
    files = [
        V8,
        ROOT / "experiment.py",
        ROOT / "test_distill.py",
        *[ROOT / (k + ".pt") for k in STUDENTS],
        *[Path(v8["final"][k]["path"]) for k in "AC"],
    ]
    obj.update(
        verdict=verdict(obj["rows"]),
        workers=[a, b],
        data=v8["training"]["data"]["files"],
        sha256={str(p): sha(p) for p in files},
        budgets=BUDGETS,
        cal_tokens=32768,
        aligned_overlap=0,
        seed=42,
        torch=torch.__version__,
    )
    validate(obj)
    path = ROOT / "results.json"
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))
    print("DONE9", sha(path))


if __name__ == "__main__":
    main()
