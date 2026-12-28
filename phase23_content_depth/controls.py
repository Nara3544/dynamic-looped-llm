"""Content-blind baselines. Search the entire 4**6 space on val."""

from itertools import product

import numpy as np
import torch

from phase23_content_depth.model import load, prior
from phase23_content_depth.tasks import HERE, SEEDS, T, splits

PROFILES = np.array(list(product(range(1, 5), repeat=T)), dtype=np.int64)


def apply_plan(model, x, plan):
    base = model.embed(x)
    h = model.step(base, base, 0)
    for i in range(1, 4):
        h = torch.where((plan > i).unsqueeze(-1), model.step(base, h, i), h)
    return model.head(model.readout(h))


@torch.inference_mode()
def grid(model, val, ids, per_depth, batch=4096):
    x, y, d = val
    idx = np.concatenate([np.flatnonzero(d == j)[:per_depth] for j in range(1, 5)])
    a = torch.from_numpy(x[idx]).to("mps")
    b = torch.from_numpy(y[idx, -1]).to("mps")
    n = len(a)
    bs = max(1, batch // n)
    correct = []
    for chunk in torch.from_numpy(PROFILES[ids]).to("mps").split(bs):
        plan = chunk[:, None, :].expand(-1, n, T).reshape(-1, T)
        tokens = a.repeat(len(chunk), 1)
        pred = torch.cat(
            [
                apply_plan(model, u, v)[:, -1].argmax(-1)
                for u, v in zip(tokens.split(batch), plan.split(batch), strict=True)
            ]
        )
        correct.append((pred.reshape(-1, n) == b).reshape(-1, 4, per_depth).sum(2))
    scores = np.full((len(PROFILES), 4), -1, dtype=np.int64)
    scores[ids] = torch.cat(correct).cpu().numpy()
    return scores


def shortlist(scores, keep):
    chosen = set()
    for cost in range(T, 4 * T + 1):
        ix = np.flatnonzero((PROFILES.sum(1) == cost) & (scores[:, 0] >= 0))
        for hard in (True, False):

            def key(i, hard=hard):
                a, b = scores[i, 3], scores[i].sum()
                return (a, b) if hard else (b, a)

            chosen.update(sorted(ix, key=key, reverse=True)[:keep])
    return np.array(sorted(chosen))


def frontier(scores, objective):
    """Choose a validation winner per cost; retain best mixtures at evaluation."""
    costs = PROFILES.sum(1)
    primary = scores[:, 3] if objective == "hard" else scores.sum(1)
    secondary = scores.sum(1) if objective == "hard" else scores[:, 3]
    result = {}
    for cost in range(T, T * 4 + 1):
        idx = max(
            np.flatnonzero(costs == cost), key=lambda i: (primary[i], secondary[i])
        )
        result[cost] = (int(idx), int(primary[idx]), int(secondary[idx]))
    return result


def fixed_plan(fr, n, budget, seed):
    """Best val mixture of two profiles with one fractional-row correction."""
    assert n * T <= budget <= 4 * n * T
    options = []
    for lo in fr:
        for hi in fr:
            if lo * n <= budget <= hi * n and lo < hi:
                count, rem = divmod(int(budget - lo * n), hi - lo)
                mix = {lo: n - count - int(rem > 0), hi: count}
                if rem:
                    mix[lo + rem] = 1
                val = tuple(sum(fr[c][i] * m for c, m in mix.items()) for i in [1, 2])
                options.append((val, hi - lo, mix))
    _, _, mix = max(options, key=lambda z: (z[0], -z[1]))
    plan = np.concatenate(
        [np.repeat(PROFILES[fr[c][0]][None, :], m, 0) for c, m in mix.items()]
    )
    assert len(plan) == n and plan.sum() == budget
    return np.random.default_rng(seed + 1000).permutation(plan, axis=0)


def shuffled_plan(k, seed):
    return np.random.default_rng(seed + 2000).permutation(k, axis=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    val = splits()["val"]
    for seed in SEEDS:
        path = HERE / f"body-{seed}.pt"
        print("seed", seed, flush=True)
        model = load(path)
        screen = grid(model, val, np.arange(len(PROFILES)), 32)
        ix = shortlist(screen, 8)
        print("screen", len(ix), flush=True)
        semifinal = grid(model, val, ix, 256)
        ix = shortlist(semifinal, 3)
        print("semifinal", len(ix), flush=True)
        scores = grid(model, val, ix, 2048)
        np.savez_compressed(
            HERE / f"grid-{seed}.npz",
            scores=scores,
            screen=screen,
            semifinal=semifinal,
            body=prior.digest(path),
        )
        print(frontier(scores, "hard"), flush=True)
