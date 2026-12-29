"""Branch D diagnostic: actually optimize conditional expected CE for private reads.

The public writer is an external frozen policy. Even-numbered positive votes
become public writes in A+B. Their count is predetermined by the integer quota.
Private decisions never change public KV. This permits exact integration of
the existing linear read policy on teacher-forced inputs, not on free generation.
"""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from distill_gate_100m import ce
from dynamic_100m import BudgetFeedback, route, routed
from dynamic_data_100m import load_policy, write_json
from dynamic_teacher_100m import counterfactual_logits
from exact_loop_100m import linear_marginals
from screen_branch_d import D_DATA, batches, branch_meta, d_splits, load_d
from train_section import sha

TOTAL = 205
WRITES = (0, 102)


def writer(votes, count):
    if count == 0:
        return torch.zeros_like(votes)
    public = votes & (votes.long().cumsum(-1) % 2 == 0)
    if not (public.sum(1) == count).all():
        raise ValueError("Inconsistent public quota")
    return public


def exact_loss(scores, shallow, deep, public, total):
    """Return one expected mean CE per window, with the reader graph intact."""
    if scores.device.type != "cpu" or scores.shape != public.shape:
        raise ValueError("The exact marginal recursion requires paired CPU arrays")
    writes = public.sum(-1)
    if not (writes == writes[0]).all() or writes[0] > total:
        raise ValueError("Need equal, feasible public counts")
    private = ~public
    choices = scores[private].view(len(scores), -1)
    p = linear_marginals(choices, total - int(writes[0]))
    probability = public.double().masked_scatter(private, p)
    if not torch.allclose(
        probability.sum(-1),
        torch.full_like(probability[:, 0], total),
        rtol=0,
        atol=1e-9,
    ):
        raise RuntimeError("Lost expected read budget")
    return (shallow.double() + probability * (deep.double() - shallow.double())).mean(
        -1
    )


@torch.no_grad()
def tables(m, data, halt, guide, cal, *, evaluate=False):
    curve = BudgetFeedback.from_calibration(cal)
    cut = cal["thresholds"]["1.40"]
    for x, y in batches(data, 2, m.freq.device):
        first = m.first_pass(x)
        active = route(guide(*first[:2]), cut, TOTAL, curve)
        features = guide.features(*first[:2]).cpu()
        measures = {}
        for count in WRITES:
            public = writer(active, count)
            a, b = counterfactual_logits(m, first, halt, public.float(), public.float())
            measures[count] = (ce(a, y).cpu(), ce(b, y).cpu(), public.cpu())
            del a, b
        fixed = ce(routed(m, first, halt, active), y).cpu() if evaluate else None
        yield features, active.cpu(), measures, fixed


def chunks(iterator, size=8):
    """Combine small MPS batches to amortize CPU differentiation of the recursion."""
    pending = []
    for v in iterator:
        pending.append(v)
        if len(pending) == size:
            yield combine(pending)
            pending = []
    if pending:
        yield combine(pending)


def combine(items):
    z, active, values, fixed = zip(*items, strict=True)
    data = {
        n: tuple(torch.cat(ls) for ls in zip(*(v[n] for v in values), strict=True))
        for n in WRITES
    }
    return (
        torch.cat(z),
        torch.cat(active),
        data,
        None if fixed[0] is None else torch.cat(fixed),
    )


def run(model, stream, dev, h, g, cal):
    cut = cal["thresholds"]["1.40"]
    readers = {
        (n, scale): copy.deepcopy(g.net).cpu().requires_grad_(True)
        for n in WRITES
        for scale in (4, 12)
    }
    start = copy.deepcopy(g.net).cpu().requires_grad_(False)
    groups = [
        {"params": net.parameters(), "peak": 0.0012 / scale}
        for (_, scale), net in readers.items()
    ]
    optim = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = math.ceil((len(stream) - 1) / (16 * 512))
    for i, (features, _, data, _) in enumerate(
        chunks(tables(model, stream, h, g, cal))
    ):
        optim.zero_grad(set_to_none=True)
        for group in optim.param_groups:
            group["lr"] = group["peak"] * (
                0.15 + 0.425 * (1 + math.cos(math.pi * i / steps))
            )
        for (n, scale), net in readers.items():
            scores = (net(features).squeeze(-1) - cut) * scale
            loss = exact_loss(scores, *data[n], TOTAL).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
        optim.step()
        if (i + 1) % 8 == 0:
            print("optimized", i + 1, "/", steps, flush=True)
    records = {}
    with torch.no_grad():
        for features, active, data, fixed in chunks(
            tables(model, dev, h, g, cal, evaluate=True)
        ):

            def collect(key, v, records=records):
                records.setdefault(key, []).extend(v.tolist())

            collect("205/deterministic", fixed.double().mean(1))
            for n, (low, high, _public) in data.items():
                collect(
                    f"{n}/deterministic",
                    torch.where(active, high, low).double().mean(1),
                )
            original = start(features).squeeze(-1)
            for (n, scale), net in readers.items():
                before = exact_loss((original - cut) * scale, *data[n], TOTAL)
                after = exact_loss(
                    (net(features).squeeze(-1) - cut) * scale, *data[n], TOTAL
                )
                collect(f"{n}/{scale}/before", before)
                collect(f"{n}/{scale}/after", after)
    ce_table = {k: float(np.mean(v)) for k, v in records.items()}
    return {
        "train": len(stream) - 1,
        "dev": len(dev) - 1,
        "steps": steps,
        "slots": TOTAL,
        "ce": ce_table,
        "per_window_ce": records,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--data", type=Path, default=D_DATA)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error("Choose a new result file")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model, streams, _ = load_d(a.device, a.data)
    parts = d_splits(streams, gate_start=20971520, gate_windows=1024)
    h, g, cal, _fit = load_policy(a.policy, model, branch_meta())
    result = run(model, parts["gate"], parts["dev"][: 128 * 512 + 1], h, g, cal)
    result.update(policy_sha256=sha(a.policy), train_begin=20971520)
    write_json(a.out, result)
    print(result["ce"], flush=True)


if __name__ == "__main__":
    main()
