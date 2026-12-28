"""Held-out evaluation only. Requires all six validation choices to be locked."""

import hashlib
import json
import sys

import numpy as np
import torch

from calibrate import MODES
from fit import original, shorten
from local_gate import CKPT, OUT, A, digest, load, rollout, sr

B = OUT.parent / "step_b"
sys.path.insert(0, str(B))
import router as step_b

OOD_SEED = 20261229
SETS = ("test", "short1", "short2", "ood5")
METHODS = (
    "fixed4",
    "step_b",
    *(
        name + suffix
        for name in MODES
        for suffix in ("", "_position", "_aligned", "_shuffle")
    ),
)


def ood(n=8192):
    rng = np.random.default_rng(OOD_SEED)
    found = {}
    while len(found) < n:
        size = n - len(found)
        x = rng.integers(sr.OP, sr.QUERY, (size, sr.T))
        x[:, 0] = rng.integers(sr.N, size=size)
        x[:, -1] = sr.QUERY
        j = sr.L - 5
        pre = x[:, 1:j]
        pre[:] = np.where(
            rng.random(pre.shape) < 0.25, rng.integers(sr.SET, sr.OP, pre.shape), pre
        )
        x[:, j] = rng.integers(sr.SET, sr.OP, size)
        for row in x:
            found[row.tobytes()] = row
    x = np.stack(list(found.values()))
    return x, sr.execute(x)[:, -1], np.full(n, 5)


def datasets(data):
    x, y, d = data["test"]
    return {
        "test": (x, y[:, -1], d),
        **{f"short{i}": (shorten(x, i), y[:, -1], d) for i in (1, 2)},
        "ood5": ood(),
    }


def position(shape, total, seed, aligned=False):
    """Fixed priorities from B's validation bank. No input content, d, or answer."""
    n, t = shape
    order = [7, 6, 7, 8, 8, 8, 6, 7, 6] + [
        j for j in (5, 4, 3, 2, 1, 0, 9) for _ in range(3)
    ]
    # Keep the first t columns, or align to the right edge as an extra control.
    offset = sr.T - t if aligned else 0
    order = [j - offset for j in order if offset <= j < offset + t]
    extra, rem = divmod(int(total) - n * t, n)
    profile = np.ones(t, dtype=np.int32)
    np.add.at(profile, order[:extra], 1)
    k = np.tile(profile, (n, 1))
    if rem:
        rows = np.random.default_rng(seed + 1000).permutation(n)[:rem]
        k[rows, order[extra]] += 1
    assert k.sum() == total and k.min() >= 1 and k.max() <= 4
    return k


def shuffled(k, seed):
    return k[np.random.default_rng(seed + 2000).permutation(len(k))]


@torch.no_grad()
def dynamic(model, gate, tau, x):
    device = next(model.parameters()).device
    out = [
        rollout(model, b, gate, tau) for b in torch.from_numpy(x).to(device).split(256)
    ]
    logits, k = map(torch.cat, zip(*out))
    return logits.argmax(-1).cpu().numpy(), k.int().cpu().numpy()


def stats(pred, k, answer, d, ref):
    res = {}
    for key in ("all", *map(str, np.unique(d))):
        sel = np.ones(len(d), bool) if key == "all" else d == int(key)
        hits = int((pred[sel] == answer[sel]).sum())
        base = int((ref[sel] == answer[sel]).sum())
        ks = k[sel]
        n = len(ks)
        res[key] = {
            "n": n,
            "correct": hits,
            "accuracy_pct": 100 * hits / n,
            "delta_pt": 100 * (hits - base) / n,
            "mean_k": float(ks.mean()),
            "total_k": int(ks.sum()),
            "k_by_token": ks.mean(0).tolist(),
            "k_counts": np.bincount(ks.flatten(), minlength=5)[1:].tolist(),
        }
    return res


def criteria(metrics, mode):
    ks = {s: metrics[s][mode]["all"]["mean_k"] for s in SETS}
    gaps = {
        s: {key: metrics[s][mode][key]["delta_pt"] for key in ("all", "4")}
        for s in SETS[:-1]
    }
    in_domain = all(v >= -1 for r in gaps.values() for v in r.values())
    novel = metrics["ood5"][mode]["5"]["delta_pt"] >= -2
    budget = ks["test"] <= 1.8
    strict = max(ks.values()) <= 1.8
    return {
        "test_budget": budget,
        "all_sets_budget": strict,
        "normal_and_shifts": in_domain,
        "ood": novel,
        "passed": budget and in_domain and novel,
        "strict_passed": strict and in_domain and novel,
    }


def verify():
    manifest = json.loads((OUT / "locked.json").read_text())
    for mode in MODES:
        for seed in sr.SEEDS:
            key = f"{mode}-{seed}"
            lock = manifest["runs"][key]
            assert lock["checkpoint_sha256"] == digest(CKPT / f"{key}.pt")
            assert lock["val_file_sha256"] == digest(OUT / f"val-{key}.json")
    return manifest


def run(seed, splits, device):
    models = {mode: load(CKPT / f"{mode}-{seed}.pt", device) for mode in MODES}
    model = models["fixed"][0]
    prior = json.loads((B / f"val-{seed}.json").read_text())
    path = B / f"router-{seed}.pt"
    assert digest(path) == prior["router_sha256"]
    gate_b = step_b.make_router(device)
    gate_b.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    gate_b.eval()
    metrics = {}
    for name, (x, y, d) in splits.items():
        answers = {
            "fixed4": step_b.predict(
                model, x, schedule=np.full(x.shape, 4, dtype=np.int32)
            ),
            "step_b": step_b.predict(model, x, router=gate_b, tau=prior["tau"]),
        }
        if name == "test":
            with (
                np.load(A / f"VariableLooped-{seed}-test.npz") as a,
                np.load(B / f"test-{seed}.npz") as b,
            ):
                np.testing.assert_array_equal(answers["fixed4"][0], a["pred"][:, 3])
                for ix, key in enumerate(("router_pred", "router_k")):
                    np.testing.assert_array_equal(answers["step_b"][ix], b[key])
        for mode, policy in models.items():
            pred, k = dynamic(*policy, x)
            answers[mode] = pred, k
            plans = {
                "position": position(x.shape, k.sum(), seed),
                "aligned": position(x.shape, k.sum(), seed, True),
                "shuffle": shuffled(k, seed),
            }
            for key, plan in plans.items():
                label = f"{mode}_{key}"
                assert plan.sum() == k.sum()
                answers[label] = (
                    answers[f"{mode}_position"]
                    if key == "aligned" and x.shape[1] == sr.T
                    else step_b.predict(model, x, schedule=plan)
                )
                np.testing.assert_array_equal(answers[label][1], plan)
        metrics[name] = {
            a: stats(p, k, y, d, answers["fixed4"][0]) for a, (p, k) in answers.items()
        }
        np.savez_compressed(
            OUT / f"{name}-{seed}.npz",
            x=x,
            answer=y,
            depth=d,
            **{a + "_pred": p for a, (p, k) in answers.items()},
            **{a + "_k": k.astype(np.uint8) for a, (p, k) in answers.items()},
        )
        print(
            seed,
            name,
            [
                (
                    a,
                    round(r["all"]["mean_k"], 4),
                    round(r["all"]["accuracy_pct"], 3),
                    round(r.get("4", r["all"])["delta_pt"], 3),
                )
                for a, r in metrics[name].items()
            ],
            flush=True,
        )
    return {
        "seed": seed,
        "metrics": metrics,
        "gates": {mode: criteria(metrics, mode) for mode in MODES},
        "step_b_sha256": prior["router_sha256"],
        "step_b_tau": prior["tau"],
    }


def pair(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def aggregate(runs):
    return {
        s: {
            m: {
                key: {
                    f: pair([r["metrics"][s][m][key][f] for r in runs])
                    for f in ("accuracy_pct", "delta_pt", "mean_k")
                }
                for key in runs[0]["metrics"][s][m]
            }
            for m in METHODS
        }
        for s in SETS
    }


def main():
    manifest = verify()
    torch.set_num_threads(2)
    data = original()
    splits = datasets(data)
    audit = {
        s: {
            "n": len(x),
            "length": x.shape[1],
            "unique": len(set(map(bytes, x))),
            "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "by_depth": {str(i): int((d == i).sum()) for i in np.unique(d)},
        }
        for s, (x, y, d) in splits.items()
    }
    runs = [run(seed, splits, "mps") for seed in sr.SEEDS]
    gates = {
        mode: {
            k: all(r["gates"][mode][k] for r in runs) for k in runs[0]["gates"][mode]
        }
        for mode in MODES
    }
    out = {
        "torch": str(torch.__version__),
        "device": "mps",
        "ood_seed": OOD_SEED,
        "data": audit,
        "selection": manifest,
        "runs": runs,
        "summary": aggregate(runs),
        "gates": gates,
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(gates)


if __name__ == "__main__":
    main()
