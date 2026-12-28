"""Randomization over full token schedules, stratified within bags of operations."""

import numpy as np

N_PERM = 9999


def assignment(rng, groups, n, draws=1):
    """Each row is an independent uniform permutation (including fixed points)."""
    base = np.broadcast_to(np.arange(n, dtype=np.int16), (draws, groups, n))
    return rng.permuted(base, axis=2)


def assigned(schedules, perm):
    return np.take_along_axis(schedules, perm[..., None], axis=1)


def budget(schedules):
    """Exact number of active updates for each (loop, position)."""
    return np.stack([(schedules >= k).sum((0, 1)) for k in range(1, 5)])


def randomization(hits, draws=N_PERM):
    """Shared permutations across training seeds, paired on the same questions."""
    seeds, groups, n, _ = hits.shape
    observed = np.trace(hits, axis1=2, axis2=3).sum(1)
    rng = np.random.default_rng(82351)
    counts = np.empty((draws, seeds), dtype=np.int32)
    off = np.arange(groups * n) * n
    for i in range(0, draws, 64):
        block = counts[i : i + 64]
        perms = assignment(rng, groups, n, len(block))
        idx = off + perms.reshape(len(block), -1)
        for s in range(seeds):
            block[:, s] = hits[s].ravel()[idx].sum(1)

    def test(scores, obs, denom):
        exceed = int((scores >= obs).sum())
        return {
            "p_greater_equal": (exceed + 1) / (draws + 1),
            "ge_count": exceed,
            "null_mean": float(scores.mean() / denom),
            "null_sd": float(scores.std(ddof=1) / denom),
            "null_95": (np.quantile(scores, [0.025, 0.975]) / denom).tolist(),
        }

    return {
        "draws": draws,
        "rng": 82351,
        "pooled": test(counts.sum(1), observed.sum(), groups * n * seeds),
        "by_seed": [test(counts[:, j], observed[j], groups * n) for j in range(seeds)],
    }


def bootstrap(diff, draws=10000):
    """Paired bag bootstrap, same resampled bags for all seeds."""
    means = diff.mean((0, 2))
    rng = np.random.default_rng(27182)
    samples = rng.choice(means, (draws, len(means))).mean(1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def summary(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "values": a.tolist()}


def analyze(schedules, grid, y, fires, same_order=False, draws=N_PERM):
    s, g, n, length = schedules.shape
    assert grid.shape == (s, g, n, n)
    assert np.all((schedules >= 1) & (schedules <= 4))
    hits = grid == y.reshape(1, g, n, 1)
    original = hits.diagonal(axis1=2, axis2=3)
    if same_order:
        hits = np.stack([hits[:, :, :5, :5], hits[:, :, 5:, 5:]], axis=2).reshape(
            s, 2 * g, 5, 5
        )
        schedules = schedules.reshape(s, 2 * g, 5, length)
    groups, width = hits.shape[1:3]
    exact = hits.mean(3).reshape(s, g, n)
    delta = original - exact
    perm = assignment(np.random.default_rng(82351), groups, width)[0]
    first = np.take_along_axis(hits, perm[None, ..., None], 3).reshape(s, g, n)
    checks = []
    for schedule in schedules:
        swapped = assigned(schedule, perm)
        np.testing.assert_array_equal(budget(schedule), budget(swapped))
        np.testing.assert_array_equal(schedule.sum(1), swapped.sum(1))
        checks.append(
            {
                "total": int(schedule.sum()),
                "shuffled_total": int(swapped.sum()),
                "question": int(schedule[:, :, -1].sum()),
                "shuffled_question": int(swapped[:, :, -1].sum()),
                "active_per_depth_position": budget(schedule).tolist(),
                "changed_fraction": float((schedule != swapped).any(-1).mean()),
            }
        )
    flat = schedules.reshape(s, -1, length)
    # Marginal expected K of the donor under a uniform within-group permutation.
    donor = np.broadcast_to(schedules.mean(2, keepdims=True), schedules.shape).reshape(
        s, -1, length
    )
    by_fire = {}
    for f in [None, *np.unique(fires).tolist()]:
        mask = np.ones(len(fires), dtype=bool) if f is None else fires == f

        def rate(x, mask=mask):
            return summary(x.reshape(s, -1)[:, mask].mean(1))

        by_fire["all" if f is None else str(f)] = {
            "n": int(mask.sum()),
            "K": summary(flat[:, mask].mean((1, 2))),
            "Kq": summary(flat[:, mask, -1].mean(1)),
            "shuffled_K": summary(donor[:, mask].mean((1, 2))),
            "shuffled_Kq": summary(donor[:, mask, -1].mean(1)),
            "learned": rate(original),
            "shuffled": rate(exact),
            "delta": rate(delta),
            "first_draw": rate(first),
        }
    return {
        "by_fire": by_fire,
        "budget": checks,
        "permutation": randomization(hits, draws),
        "bag_bootstrap_delta_95": bootstrap(delta),
    }
