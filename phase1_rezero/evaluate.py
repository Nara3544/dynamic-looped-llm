"""One GPU for each budget checkpoint. From the V7 root run torchrun --standalone --nproc-per-node=2 -m phase1_rezero.evaluate."""

from contextlib import nullcontext
import json, math, os, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from phase1_finishing.branch import RUN as OLD_RUNS
from phase1_finishing.load_model import load as old_load
from phase1_finishing.prepare import sha
from phase1_lm_gate import core
from phase1_lm_gate.experiment import (
    split,
    batches,
    amp,
    calibrate,
    controls,
    evaluate,
    DOMAINS,
    DATA,
)
from phase1_rezero.model import load, RUN, step
from phase1_rezero.verdict import verdict, BUDGETS, validate

ROOT = Path("phase1_rezero")
V6 = Path("phase1_finishing/results.json")
V7 = Path("phase1_lm_gate/results.json")
CHECKPOINTS = {"final": "latest.pt", "iso": "iso.pt"}
RUNS = {**OLD_RUNS, "C": RUN}


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def movement(m, data):
    sums = torch.zeros((4, 2), device="cuda", dtype=torch.float64)
    n = 0
    for x, _ in batches(data, 4):
        with amp():
            base, rope = core.start(m, x)
            h = base
            for i in range(4):
                prev = h
                h = m.loop(prev, base, rope, i)
                sums[i, 0] += (h - prev).float().norm(dim=-1).double().sum()
                sums[i, 1] += (
                    F.cosine_similarity(h.float(), prev.float(), dim=-1).double().sum()
                )
        n += x.numel()
    assert n == len(data) - 1
    return [
        dict(loop=i, l2=l, cosine=c, n=n)
        for i, (l, c) in enumerate((sums / n).tolist(), 1)
    ]


def position_mask(gains, limits):
    pos = torch.ones(gains.shape[-1], dtype=torch.long, device=gains.device)
    for i, n in enumerate(limits):
        pos[gains[i].masked_fill(pos != i + 1, -torch.inf).topk(n).indices] += 1
    return pos


@torch.no_grad()
def gain_table(m, cal):
    gains = []
    for x, y in batches(cal):
        with amp():
            _, _, l = core.teacher(m, x, y)
            gains.append(l[1:4] - l[2:5])
    return torch.cat(gains, 1).mean(1)


def tail_limits(limits, width):
    return tuple(round(n * width / core.T) for n in limits)


@torch.no_grad()
def tail_score(m, x, y, method, limits, th, gains, rng, patterns, exact):
    # Only the short final window differs between V7 and strict count matching.
    t = x.shape[1]
    q = tail_limits(limits, t) if exact else limits
    with amp():
        if method == "margin":
            if exact:
                # Use the known number of positions in this context, never future scores.
                with patch.object(core, "T", t):
                    logits, d = core.run(m, x, "margin", q, th)
            else:
                logits, d = core.run(m, x, "margin", q, th)
        else:
            if method == "position":
                pos = position_mask(gains[:, :t] if exact else gains, q)
                pattern = pos[None, :t]
            else:
                if exact:
                    p = np.repeat(
                        np.arange(1, 5), [t - q[0], q[0] - q[1], q[1] - q[2], q[2]]
                    )
                else:
                    p = patterns[rng.integers(len(patterns))]
                pattern = torch.tensor(rng.permutation(p)[:t], device=x.device)[None]
            logits, d = core.run(m, x, pattern)
        hist = torch.bincount(d.flatten(), minlength=5)[1:].tolist()
        if exact:
            assert hist == [t - q[0], q[0] - q[1], q[1] - q[2], q[2]]
        return core.ce(logits, y).double().sum().item(), hist


@torch.no_grad()
def score_pair(m, z, method, limits, th, gains, pos, patterns):
    n = len(z) - 1
    whole, rem = divmod(n, core.T)
    assert rem > 0
    policy = {"margin": "margin", "position": pos, "shuffle": patterns}[method]
    head = evaluate(m, z[: whole * core.T + 1], policy, limits, th)
    x, y = next(batches(z[-rem - 1 :]))
    rng = np.random.default_rng(42)
    if method == "shuffle":
        for _ in range(whole):
            rng.permutation(patterns[rng.integers(len(patterns))])
    items = []
    for exact in (False, True):
        loss, hist = tail_score(
            m, x, y, method, limits, th, gains, rng, patterns, exact
        )
        counts = [u + v for u, v in zip(head["counts"], hist)]
        ce = (head["n"] * head["ce"] + loss) / n
        items.append(
            dict(
                ce=ce,
                ppl=math.exp(ce),
                counts=counts,
                n=n,
                mean_k=sum(i * c for i, c in enumerate(counts, 1)) / n,
            )
        )
    return items


@torch.no_grad()
def score(b, point, val, cal, train, v6, v7):
    path = Path("runs") / RUNS[b] / CHECKPOINTS[point]
    digest = sha(path)
    if b != "C" and point == "final":
        assert digest == v7["sha256"][str(path)]
    m = (load if b == "C" else old_load)(path, 4, "cuda").requires_grad_(False)
    rows, strict, cuts, audit = {}, {}, {}, {}
    x, y = next(batches(cal, 2))
    if b == "C":
        assert m.alpha.tolist() == train[point]["alpha"]
        audit["movement"] = {s: movement(m, z) for s, z in val.items()}
        audit["alpha"] = m.alpha.tolist()
    for k in range(1, 5):
        key = str(k)
        rows[key] = {s: evaluate(m, z, k) for s, z in val.items()}
        if b != "C":
            for s, r in rows[key].items():
                assert abs(r["ce"] - v6[b][point]["val"][key][s]["ce"]) < 1e-4
    # Only this worker's ReZero evaluations need the scaled whole-pass transition.
    # Reuse V7's exact calibration, causal halting, readout and control code.
    with patch.object(core, "step", step) if b == "C" else nullcontext():
        if b == "C":
            audit["fp32"] = core.check(m, x[:, :128], y[:, :128])
            audit["fp16"] = core.check(m, x, y, True)
            gains = gain_table(m, cal)
        audit["prefix"] = {}
        for budget, q in BUDGETS.items():
            th = calibrate(m, "margin", cal, q)
            cuts[budget] = th
            with amp():
                audit["prefix"][budget] = core.prefix(m, x, "margin", q, th)
            if b != "C":
                key = "margin_" + budget
                rows[key] = {s: evaluate(m, z, "margin", q, th) for s, z in val.items()}
                if b == "B" and point == "final":
                    ref = v7["rows"][key.replace("1.98", "1.96")]
                    audit.setdefault("v7_delta_ce", {})[budget] = {
                        s: r["ce"] - ref[s]["ce"] for s, r in rows[key].items()
                    }
            else:
                pos, patterns = controls(m, cal, q, th)
                assert torch.equal(pos, position_mask(gains, q))
                for method in ("margin", "position", "shuffle"):
                    key = method + "_" + budget
                    rows[key], strict[key] = {}, {}
                    for s, z in val.items():
                        rows[key][s], strict[key][s] = score_pair(
                            m, z, method, q, th, gains, pos, patterns
                        )
                if budget == "1.98":
                    for method, policy in [
                        ("margin", "margin"),
                        ("position", pos),
                        ("shuffle", patterns),
                    ]:
                        ref = evaluate(m, val["classic_phil"], policy, q, th)
                        r = rows[method + "_" + budget]["classic_phil"]
                        assert (
                            ref["counts"] == r["counts"]
                            and abs(ref["ce"] - r["ce"]) < 1e-8
                        )
            print("SCORED8", point, b, budget, flush=True)
    obj = dict(rows=rows, cuts=cuts, audit=audit, path=str(path), sha256=digest)
    if b == "C":
        obj["strict"] = strict
    return obj


def main():
    start = time.monotonic()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(42)
    point = list(CHECKPOINTS)[rank]
    train = read(ROOT / "training.json")
    v6, v7 = read(V6), read(V7)
    assert sha(V7) == "5d49e0feb077fabb6c3681ba55a1d5d491dea194d3d0677e382202c9b747d938"
    for f, h in v7["sha256"].items():
        if f.endswith(".py"):
            assert sha(Path(f)) == h
    assert train["data"]["files"] == v7["data"]
    assert all(sha(DATA / k) == v for k, v in v7["data"].items())

    def arr(name):
        return np.memmap(DATA / (name + ".bin"), mode="r", dtype="<u2")

    val = {s: arr("val_" + s) for s in DOMAINS}
    _, cal = split(arr("train"), val)
    obj = {}
    for b in ("C", "A", "B"):
        obj[b] = score(b, point, val, cal, train, v6, v7)
        (ROOT / f"{point}_{b}.json").write_text(json.dumps(obj[b], allow_nan=False))
    obj.update(
        verdict=verdict(obj),
        strict_verdict=verdict(obj, strict=True),
        seconds=time.monotonic() - start,
    )
    (ROOT / f"{point}.json").write_text(json.dumps(obj, allow_nan=False))
    print("EVAL_DONE8", point, obj["seconds"], flush=True)


def combine():
    files = [V6, V7, *sorted(ROOT.glob("*.py")), Path("runs") / RUN / "metrics.jsonl"]
    result = dict(
        training=read(ROOT / "training.json"),
        budgets=BUDGETS,
        cal_tokens=32768,
        sha256={str(p): sha(p) for p in files},
    )
    for point in CHECKPOINTS:
        result[point] = read(ROOT / f"{point}.json")
        for b in RUNS:
            r = result[point][b]
            assert sha(Path(r["path"])) == r["sha256"]
    validate(result)
    (ROOT / "results.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print("DONE8", sha(ROOT / "results.json"), flush=True)


if __name__ == "__main__":
    main()
