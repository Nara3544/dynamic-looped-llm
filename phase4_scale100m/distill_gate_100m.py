"""Train the existing gate on frozen features. No writes to the training checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from infer_100m import inference_model, load_model, quota
from train_section import sha

GROUPS = {"general": "一般", "modern_phil": "現代哲学", "classic_phil": "古典哲学"}
BUDGETS = (1.30, 1.40, 1.50, 1.60, 1.80, 1.98)
LIMIT = 0.020


def body_hash(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if not name.startswith("gate."):
            digest.update(name.encode())
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def windows(data, seq):
    # Same shift and shard-initial EOS as train_section.batch, reset per split.
    for i in range(0, len(data), seq):
        y = data[i : i + seq]
        x = np.empty_like(y)
        x[0] = data[i - 1] if i else 0
        x[1:] = y[:-1]
        yield x, y


def check_disjoint(parts, seq):
    seen = {}
    for name, stream in parts.items():
        if not len(stream):
            raise ValueError(f"Empty split: {name}")
        for other, previous in parts.items():
            if other != name and np.shares_memory(previous, stream):
                raise ValueError(f"Overlapping source ranges: {other}, {name}")
        for x, y in windows(stream, seq):
            # Compare actual tokenized inputs as well as full label windows.
            for role, ids in (("input", x), ("labels", y)):
                key = (role, hashlib.sha256(ids.tobytes()).digest())
                owner = seen.setdefault(key, name)
                if owner != name:
                    raise ValueError(f"Duplicate {role} window: {owner}, {name}")


def dataset(root, sig, train_windows, cal_windows):
    path = root / "manifest.json"
    if sha(path) != sig["data"]:
        raise ValueError("Incompatible manifest")
    meta = json.loads(path.read_text())

    def read(name, info, size):
        file = root / name
        if file.stat().st_size != 2 * size or sha(file) != info["sha256"]:
            raise ValueError(f"Corrupt data: {name}")
        return np.memmap(file, mode="r", dtype="<u2")

    z = read("section1.bin", meta["shards"][0], meta["shard_tokens"])
    seq = sig["seq"]
    n, m = train_windows * seq, cal_windows * seq
    if min(n, m) <= 0 or n + m > len(z):
        raise ValueError("Need nonoverlapping train and calibration windows")
    parts = {"train": z[:n], "calibration": z[-m:]}
    for group in GROUPS:
        info = meta["validation"][group]
        parts[group] = read(f"val_{group}.bin", info, info["tokens"])
    check_disjoint(parts, seq)
    return parts


def examples(model, stream, seq):
    for pair in windows(stream, seq):
        yield tuple(
            torch.tensor(z.astype("int64"), device=model.freq.device)[None]
            for z in pair
        )


def ce(logits, y):
    return F.cross_entropy(
        logits.float().flatten(0, 1), y.flatten(), reduction="none"
    ).view_as(y)


def gain(model, first, y):
    _base, h, rope = first
    one = ce(model.head(h, rope), y)
    two = ce(model.routed_head(*first, torch.ones_like(y, dtype=torch.bool)), y)
    return one - two


@torch.no_grad()
def features(model, stream, seq, teacher):
    hidden, labels = [], []
    for x, y in examples(model, stream, seq):
        first = model.first_pass(x)
        _, h, rope = first
        if teacher == "entropy":
            lp = model.head(h, rope).float().log_softmax(-1)
            target = -(lp.exp() * lp).sum(-1)
        elif teacher == "delta_ce":
            target = gain(model, first, y)
        else:
            raise ValueError("Unknown teacher")
        hidden.append(h[0].cpu())
        labels.append(target[0].cpu())
    return torch.cat(hidden), torch.cat(labels)


def fit(model, stream, seq, teacher, epochs, seed):
    model.eval().requires_grad_(False)
    before = body_hash(model)
    h, labels = features(model, stream, seq, teacher)
    labels = (labels - labels.mean()) / labels.std(unbiased=False).clamp_min(1e-6)
    gate = model.gate.requires_grad_(True)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(h), generator=rng).split(2048):
            pred = model.gate_scores(h[idx].to(model.freq.device))
            loss = F.mse_loss(pred, labels[idx].to(pred.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(h))
    gate.zero_grad(set_to_none=True)
    gate.requires_grad_(False)
    if body_hash(model) != before:
        raise RuntimeError("Backbone changed during distillation")
    return {"body_sha256": before, "mse": losses}


@torch.inference_mode()
def calibrate(model, data, seq):
    scores, gains = [], []
    for x, y in examples(model, data, seq):
        first = model.first_pass(x)
        scores.append(model.gate_scores(first[1]))
        gains.append(gain(model, first, y))
    s = torch.cat(scores).flatten()
    cuts = {f"{k:.2f}": torch.quantile(s, 2 - k).item() for k in BUDGETS}
    return cuts, torch.cat(gains).mean(0)


@torch.inference_mode()
def evaluate(model, stream, seq, cuts, positions, seed):
    rng = torch.Generator().manual_seed(seed)
    n = len(stream)
    losses = {
        key: torch.zeros(3, device=positions.device, dtype=torch.float64)
        for key in cuts
    }
    counts = {
        key: torch.zeros(3, device=positions.device, dtype=torch.long) for key in cuts
    }
    fixed = torch.zeros(2, device=positions.device, dtype=torch.float64)
    for x, y in examples(model, stream, seq):
        width = x.size(1)
        first = model.first_pass(x)
        _, h, rope = first
        scores = model.gate_scores(h)
        fixed[0] += ce(model.head(h, rope), y).double().sum()
        fixed[1] += (
            ce(model.routed_head(*first, torch.ones_like(x, dtype=torch.bool)), y)
            .double()
            .sum()
        )
        ranked = positions[:width].argsort(descending=True).argsort()
        shuffled = torch.randperm(width, generator=rng).to(x.device)
        for key, cut in cuts.items():
            number = round((float(key) - 1) * width)
            active = quota(scores, cut, number, width)
            # Shuffle a fixed quota, independent of any validation votes or labels.
            masks = (active, (ranked < number)[None], (shuffled < number)[None])
            for j, mask in enumerate(masks):
                counts[key][j] += mask.sum()
                losses[key][j] += ce(model.routed_head(*first, mask), y).double().sum()
    one, two = (fixed / n).tolist()
    rows = {}
    for key in cuts:
        hist = counts[key].tolist()
        if len(set(hist)) != 1:
            raise RuntimeError("Unequal control budgets")
        gate, pos, shuffle = (losses[key] / n).tolist()
        rows[key] = {
            "mean_k": 1 + hist[0] / n,
            "k2_counts": hist,
            "ce": gate,
            "position_ce": pos,
            "shuffle_ce": shuffle,
            "delta_ce": gate - two,
            "beats_both": gate < min(pos, shuffle),
            "passed": gate - two <= LIMIT,
        }
    return {
        "tokens": n,
        "k1_ce": one,
        "k2_ce": two,
        "k1_delta": one - two,
        "k1_within_limit": one - two <= LIMIT,
        "rows": rows,
    }


def markdown(result):
    lines = [
        f"# K=1/2 ゲート評価（{result['teacher']}）",
        "",
        "固定 K=2 比の ΔCE が +0.020 以下なら合格。CE は nats。",
        "",
        "|区分|トークン数|固定 K=1|固定 K=2|K=1 ΔCE|出口判定|",
        "|---|---:|---:|---:|---:|---|",
    ]

    def mark(ok):
        return "PASS" if ok else "FAIL"

    for group, name in GROUPS.items():
        g = result["groups"][group]
        lines.append(
            f"|{name}|{g['tokens']}|{g['k1_ce']:.6f}|{g['k2_ce']:.6f}|{g['k1_delta']:+.6f}|{mark(g['k1_within_limit'])}|"
        )
    lines += [
        "",
        "|目標K|閾値|区分|実測K|ゲートCE|位置固定CE|シャッフルCE|ΔCE|判定|3区分合格|",
        "|---:|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for key, cut in result["thresholds"].items():
        for group, name in GROUPS.items():
            r = result["groups"][group]["rows"][key]
            lines.append(
                f"|{key}|{cut:.6f}|{name}|{r['mean_k']:.4f}|{r['ce']:.6f}|{r['position_ce']:.6f}|{r['shuffle_ce']:.6f}|{r['delta_ce']:+.6f}|{mark(r['passed'])}|{mark(result['all_pass'][key])}|"
            )
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--teacher", choices=["entropy", "delta_ce"], default="entropy")
    p.add_argument("--train-windows", type=int, default=256)
    p.add_argument("--cal-windows", type=int, default=64)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if a.epochs < 1:
        p.error("Need positive epochs")
    checkpoint_hash = sha(a.checkpoint)
    model, sig = load_model(a.checkpoint, a.device)
    parts = dataset(a.data, sig, a.train_windows, a.cal_windows)
    seq = sig["seq"]
    stats = fit(model, parts["train"], seq, a.teacher, a.epochs, a.seed)
    model = inference_model(model)
    cuts, positions = calibrate(model, parts["calibration"], seq)
    groups = {
        g: evaluate(model, parts[g], seq, cuts, positions, a.seed) for g in GROUPS
    }
    result = {
        "teacher": a.teacher,
        "seed": a.seed,
        "thresholds": cuts,
        "eval_dtype": str(model.embed.weight.dtype),
        "groups": groups,
        "limit": LIMIT,
        "checkpoint_sha256": checkpoint_hash,
        "fit": stats,
        "split_tokens": {k: len(v) for k, v in parts.items()},
        "all_pass": {
            key: all(g["rows"][key]["passed"] for g in groups.values()) for key in cuts
        },
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    (a.out / "REPORT.md").write_text(markdown(result), encoding="utf-8")
    torch.save(
        {
            "gate": model.gate.state_dict(),
            "thresholds": cuts,
            "teacher": a.teacher,
            "checkpoint_sha256": checkpoint_hash,
        },
        a.out / "gate.pt",
    )
    print(json.dumps(result["all_pass"]))
    return result


if __name__ == "__main__":
    main()
