"""From the V6 project root: torchrun --standalone --nproc-per-node=2 -m phase1_lm_gate.experiment"""

import hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from phase1_finishing.branch import RUN
from phase1_finishing.load_model import load
from phase1_lm_gate.core import T, BUDGETS, ce, check, gate, prefix, run, teacher

ROOT = Path("phase1_lm_gate")
DATA = Path("data_finishing100")
DOMAINS = ("general", "modern_phil", "classic_phil")
NTRAIN = 4096
NCAL = 64
BATCH = 8


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checkpoint(b):
    return Path("runs") / RUN[b] / "latest.pt"


def frozen(b):
    model = load(checkpoint(b), 2, "cuda").requires_grad_(False)
    assert len(model.blocks) == 6 and len(model.depth) == (2 if b == "A" else 4)
    return model


def split(data, val, ntrain=NTRAIN, ncal=NCAL):
    train = data[: ntrain * T + 1]
    cal = data[-ncal * T - 1 :]
    assert len(train) + len(cal) <= len(data)
    sets = []
    for z in (train, cal, *val.values()):
        keys = {
            hashlib.sha256(z[i : min(i + T, len(z) - 1)].tobytes()).digest()
            for i in range(0, len(z) - 1, T)
        }
        assert all(s.isdisjoint(keys) for s in sets)
        sets.append(keys)
    return train, cal


def batches(z, size=BATCH):
    for a in range(0, len(z) - 1, T * size):
        n = min((len(z) - 1 - a) // T, size)
        if n:
            v = torch.tensor(z[a : a + n * T + 1].astype("int64"), device="cuda")
            yield v[:-1].view(n, T), v[1:].view(n, T)
    r = (len(z) - 1) % T
    if r:
        v = torch.tensor(z[-r - 1 :].astype("int64"), device="cuda")[None]
        yield v[:, :-1], v[:, 1:]


def amp():
    return torch.autocast("cuda", dtype=torch.float16)


def fit(m, data):
    g = gate(m.config.d_model).cuda()
    opt = torch.optim.AdamW(g.parameters(), lr=0.003, weight_decay=0.01)
    stats = torch.zeros(3, 4, device="cuda")
    for j, (x, y) in enumerate(batches(data)):
        with amp():
            h, p, l = teacher(m, x, y)
        opt.zero_grad(set_to_none=True)
        bce = F.binary_cross_entropy_with_logits(
            g(h.float()).squeeze(-1), p[:3], reduction="none"
        )
        bce.mean().backward()
        opt.step()
        stats[0] += l[1:].mean((1, 2))
        stats[1] += p.mean((1, 2))
        stats[2, :3] += bce.detach().mean((1, 2))
        if j % 64 == 0:
            print("FIT", j, round(bce.detach().mean().item(), 6), flush=True)
    assert all(not v.requires_grad and v.grad is None for v in m.parameters())
    assert torch.isfinite(stats).all()
    l, p, b = (stats / (j + 1)).tolist()
    return g.eval().requires_grad_(False), dict(
        n=NTRAIN * T,
        steps=j + 1,
        ce=l,
        labels=p,
        bce=b[:3],
        params=sum(v.numel() for v in g.parameters()),
    )


@torch.no_grad()
def calibrate(m, g, cal, limits):
    thresholds = []
    for i in range(3):
        scores = []
        for x, _ in batches(cal):
            with amp():
                score, eligible = run(m, x, g, limits, thresholds)
            scores.append(score[eligible])
        q = 1 - limits[i] / (T if i == 0 else limits[i - 1])
        thresholds.append(torch.quantile(torch.cat(scores), q).item())
    return thresholds


@torch.no_grad()
def controls(m, cal, limits, thresholds):
    gains = []
    patterns = []
    for x, y in batches(cal):
        with amp():
            _, _, l = teacher(m, x, y)
            gains.append(l[1:4] - l[2:5])
            patterns.append(run(m, x, "margin", limits, thresholds)[1])
    # Strong position-only baseline, fixed before evaluation, based on calibration CE gains.
    gain = torch.cat(gains, 1).mean(1)
    pos = torch.ones(T, dtype=torch.long, device="cuda")
    for i, n in enumerate(limits):
        pos[gain[i].masked_fill(pos != i + 1, -torch.inf).topk(n).indices] += 1
    return pos, torch.cat(patterns).cpu().numpy()


@torch.no_grad()
def evaluate(m, data, policy, limits=None, thresholds=None):
    hist = torch.zeros(5, device="cuda", dtype=torch.long)
    loss = torch.zeros((), device="cuda", dtype=torch.float64)
    rng = np.random.default_rng(42)
    for x, y in batches(data, 4):
        with amp():
            if isinstance(policy, int):
                m.loops = policy
                logits = m(x)
                d = torch.full_like(x, policy)
            else:
                if isinstance(policy, np.ndarray):
                    p = np.stack(
                        [
                            rng.permutation(policy[rng.integers(len(policy))])[
                                : x.size(1)
                            ]
                            for _ in x
                        ]
                    )
                    p = torch.tensor(p, device="cuda")
                elif torch.is_tensor(policy):
                    p = policy[: x.size(1)].expand_as(x)
                else:
                    p = policy
                logits, d = run(m, x, p, limits, thresholds)
            loss += ce(logits, y).double().sum()
            hist += torch.bincount(d.flatten(), minlength=5)
            del logits
    counts = hist.tolist()[1:]
    n = sum(counts)
    assert n == len(data) - 1
    avg = loss.item() / n
    return dict(
        n=n,
        ce=avg,
        ppl=math.exp(avg),
        mean_k=sum(i * c for i, c in enumerate(counts, 1)) / n,
        counts=counts,
    )


def verdict(rows):
    out = {}
    for budget in BUDGETS:
        for method in ("ouro", "margin"):
            tag = method + "_" + budget
            detail = {}
            for s, r in rows[tag].items():
                diff = r["ce"] - rows["A2"][s]["ce"]
                vs = {
                    c: r["ce"] - rows[c + "_" + budget][s]["ce"]
                    for c in ("position", "shuffle")
                }
                detail[s] = dict(
                    delta_A=diff,
                    delta_controls=vs,
                    passed=diff <= 0.02 and r["mean_k"] < 2 and max(vs.values()) < 0,
                )
            out[tag] = dict(
                passed=all(v["passed"] for v in detail.values()), domains=detail
            )
    return out


def main():
    t = time.monotonic()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(42)
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    assert len(devices) == 2 and all("T4" in s for s in devices)
    prior = json.loads(Path("phase1_finishing/results.json").read_text())
    files = prior["data"]["files"]
    assert all(sha(DATA / k) == v for k, v in files.items())
    arr = lambda name: np.memmap(DATA / (name + ".bin"), mode="r", dtype="<u2")
    val = {s: arr("val_" + s) for s in DOMAINS}
    train, cal = split(arr("train"), val)
    m = frozen("B")
    x, y = next(batches(cal, 2))
    # Each worker must pass independently before training or scoring.
    audit = {"fp32": check(m, x[:, :128], y[:, :128]), "amp": check(m, x, y, True)}
    print("GATE_CHECK", rank, audit, flush=True)
    rows = {}

    def record(name, model, p, q=None, th=None):
        rows[name] = {s: evaluate(model, z, p, q, th) for s, z in val.items()}
        if name[0] in "AB":
            for s, r in rows[name].items():
                v = prior[name[0]]["final"]["val"][name[1]][s]
                assert r["n"] == v["n"] and abs(r["ce"] - v["ce"]) < 0.0001, (
                    name,
                    s,
                    r,
                    v,
                )
        print(
            "SCORED",
            name,
            *[round(r["ce"], 6) for r in rows[name].values()],
            flush=True,
        )

    if rank == 0:
        g, fit_stats = fit(m, train)
        name = "ouro"
    else:
        record("A2", frozen("A"), 2)
        for k in range(1, 5):
            record("B" + str(k), m, k)
        g = "margin"
        name = "margin"
    cuts = {}
    tests = {}
    for budget, q in BUDGETS.items():
        th = calibrate(m, g, cal, q)
        cuts[budget] = th
        with amp():
            tests[budget] = prefix(m, x, g, q, th)
        if rank == 1:
            pos, shuffled = controls(m, cal, q, th)
            record("position_" + budget, m, pos)
            record("shuffle_" + budget, m, shuffled)
        record(name + "_" + budget, m, g, q, th)
    metrics = dict(
        rows=rows,
        cuts=cuts,
        prefix=tests,
        audit=audit,
        seconds=time.monotonic() - t,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    if rank == 0:
        metrics["fit"] = fit_stats
        torch.save(
            dict(
                state=g.state_dict(),
                thresholds=cuts,
                budgets=BUDGETS,
                backbone_sha256=sha(checkpoint("B")),
            ),
            ROOT / "gate.pt",
        )
    (ROOT / f"{rank}.json").write_text(json.dumps(metrics, allow_nan=False))
    print("WORKER_DONE", rank, metrics["seconds"], flush=True)


def combine():
    a, b = [json.loads((ROOT / f"{r}.json").read_text()) for r in range(2)]
    rows = {**a.pop("rows"), **b.pop("rows")}
    assert len(rows) == 5 + len(BUDGETS) * 4
    g = gate(512)
    g.load_state_dict(
        torch.load(ROOT / "gate.pt", weights_only=True, map_location="cpu")["state"]
    )
    paths = [
        checkpoint("A"),
        checkpoint("B"),
        ROOT / "gate.pt",
        ROOT / "core.py",
        ROOT / "experiment.py",
    ]
    obj = dict(
        rows=rows,
        verdict=verdict(rows),
        ouro=a,
        margin=b,
        sha256={str(p): sha(p) for p in paths},
        gpu=[torch.cuda.get_device_name(i) for i in range(2)],
        torch=torch.__version__,
        seed=42,
        budgets=BUDGETS,
        cal_tokens=T * NCAL,
        aligned_split_overlap=0,
        data=json.loads(Path("phase1_finishing/results.json").read_text())["data"][
            "files"
        ],
    )
    (ROOT / "results.json").write_text(json.dumps(obj, allow_nan=False, indent=2))
    print("GATE_DONE", sha(ROOT / "results.json"))


if __name__ == "__main__":
    main()
