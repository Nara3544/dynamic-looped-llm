"""Use the actual Branch D tensors with the two-exit Phase 4 inference interface.

The two checkpoints differ in their injection (including pass one) and in the
normalization of the entropy gate. No token remapping or checkpoint edits.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from distill_gate_100m import GROUPS
from model_100m import Config, LoopedLM
from train_section import sha

ROOT = Path(__file__).resolve().parent
BRANCH = ROOT.parent / "phase1_branch_d"
D_WEIGHTS = BRANCH / "remote_v3_out/phase1_branch_d"
D_DATA = ROOT / ".cache/dynamic_d/phil-stage1/data_finishing100"
D_HASH = "ce423a44b7f7fb5313a02d65c166c09a76703e54ba9958f34dbdb8a122dbfc2b"
GATE_HASH = "fbecfbaf46d0c63077bcb6da1fa6528ffa0bb7ecaea879d7b7e374eb6106c88f"


class ScalarInjection(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("scale", value)

    def forward(self, x):
        h, base = x.chunk(2, -1)
        return h + self.scale * base


class BranchD(LoopedLM):
    def first_input(self, base):
        return base + self.inject.scale * base + self.depth[0]

    def first_pass(self, ids):
        rope = self.rope(ids)
        base = self.blocks[0](self.embed(ids), rope)
        h = self.first_input(base)
        for block in self.blocks[1:5]:
            h = block(h, rope)
        return base, h, rope

    def states(self, ids, k):
        if k not in (None, 1, 2):
            raise ValueError("Only the first two exits are screened")
        base, h, rope = self.first_pass(ids)
        yield h, rope
        if k != 1:
            h = self.inject(torch.cat((h, base), -1)) + self.depth[1]
            for block in self.blocks[1:5]:
                h = block(h, rope)
            yield h, rope


def load_d(device, data=D_DATA):
    path = D_WEIGHTS / "backbone/latest.pt"
    path_gate = D_WEIGHTS / "mlp_entropy.pt"
    if sha(path) != D_HASH or sha(path_gate) != GATE_HASH:
        raise ValueError("Expected the original v3 Branch D and entropy gate")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    gate = torch.load(path_gate, map_location="cpu", weights_only=True)
    sig = state["signature"]
    config = sig["config"]
    if (
        sig["branch"] != "D"
        or sig["seq"] != 512
        or config["use_qk_norm"]
        or gate["backbone_sha256"] != D_HASH
        or sha(data / "manifest.json") != sig["manifest_sha"]
    ):
        raise ValueError("Incompatible Branch D signature")
    m = BranchD(Config(**{k: config[k] for k in vars(Config()) if k in config}))
    weights = dict(state["model"])
    weights["inject.scale"] = weights.pop("gate")
    m.inject = ScalarInjection(torch.tensor(0.0))
    m.gate[0] = nn.RMSNorm(m.config.d_model, eps=1e-6)
    weights.update({"gate." + key: v for key, v in gate["state"].items()})
    m.load_state_dict(weights, strict=True)
    files = json.loads((data / "manifest.json").read_text())["files"]
    for name, digest in files.items():
        if sha(data / name) != digest:
            raise ValueError(f"Corrupt Branch D file {name}")
    streams = {
        k: np.memmap(data / (k + ".bin"), dtype="<u2", mode="r")
        for k in ("train", *["val_" + g for g in GROUPS])
    }
    cuts = {k[2:]: v[0] for k, v in gate["thresholds"].items() if k.startswith("2_")}
    return m.eval().requires_grad_(False).to(device), streams, cuts


def batches(stream, batch=4, device="mps", seq=512):
    """Exactly V10 windows and tail. A stream of n+1 token IDs scores n labels."""
    from dynamic_data_100m import batches as stream_batches

    yield from stream_batches(stream, batch, device, seq)


def v10_slots(budget, width):
    # V10 rounded the three increments separately, then collapsed them to K=2.
    return sum(
        round(n * width / 512)
        for n in ({"1.30": 129, "1.40": 180, "1.50": 231}[budget], 20, 5)
    )


@torch.no_grad()
def baseline(model, streams, thresholds):
    from distill_gate_100m import ce
    from infer_100m import quota

    source = json.loads((BRANCH / "results.json").read_text())["rows"]
    results = {}
    for group in GROUPS:
        total = dict.fromkeys(
            ["D1", "D2", *["D_2_" + k for k in ("1.30", "1.40", "1.50")]], 0.0
        )
        stream = streams["val_" + group]
        for x, y in batches(stream, device=model.freq.device):
            first = model.first_pass(x)
            scores = model.gate_scores(first[1])
            for name in total:
                if name == "D1":
                    logits = model.head(first[1], first[2])
                else:
                    mask = torch.ones_like(x, dtype=torch.bool)
                    if name != "D2":
                        key = name[-4:]
                        mask = quota(
                            scores,
                            thresholds[key],
                            v10_slots(key, x.size(1)),
                            x.size(1),
                        )
                    logits = model.routed_head(*first, mask)
                total[name] += ce(logits, y).cpu().double().sum().item()
                del logits
        n = len(stream) - 1
        results[group] = {}
        for key, value in total.items():
            ref = source[key][group]
            if ref["n"] != n:
                raise RuntimeError("Wrong validation size")
            results[group][key] = {
                "ce": value / n,
                "n": n,
                "minus_v10": value / n - ref["ce"],
            }
        print(group, results[group], flush=True)
    return results


def d_splits(
    streams,
    exit_windows=4096,
    gate_windows=4096,
    cal_windows=128,
    dev_windows=256,
    *,
    exit_start=4194304,
    gate_start=8388608,
    dev_start=30000000,
):
    """Keep fitting, threshold selection, model selection and final scoring apart."""
    import hashlib

    z = streams["train"]
    intervals = {
        "exit": (exit_start, exit_windows),
        "gate": (gate_start, gate_windows),
        "dev": (dev_start, dev_windows),
        "calibration": (len(z) - 1 - 512 * cal_windows, cal_windows),
    }
    parts = {
        name: z[start : start + 512 * n + 1] for name, (start, n) in intervals.items()
    }
    if any(
        n < 1 or len(parts[name]) != n * 512 + 1 for name, (_, n) in intervals.items()
    ):
        raise ValueError("Invalid Branch D split")
    parts.update({key: streams["val_" + key] for key in GROUPS})
    seen = {}
    for name, ids in parts.items():
        for other, stream in parts.items():
            if other != name and np.shares_memory(ids, stream):
                raise ValueError("Overlapping Branch D splits")
        for arr in (ids[:-1], ids[1:]):
            for i in range(0, len(arr), 512):
                key = hashlib.sha256(arr[i : i + 512]).digest()
                if seen.setdefault(key, name) != name:
                    raise ValueError(f"Duplicate window in {name}")
    return parts


def gate_screen(model, parts, output, seed=42):
    """Compare teachers at the same width, training sample and inference cost."""
    from dynamic_100m import BenefitGate, HaltProjection
    from train_dynamic_100m import calibrate, fit_gates

    torch.manual_seed(seed)
    gates = {}
    for key in ("kl", "gain", "entropy", "blend", "log_kl", "kl/extra", "kl/light"):
        torch.manual_seed(seed)
        gates[key] = BenefitGate(
            model.config.d_model,
            96 if key.endswith("light") else 192,
            key.endswith("extra"),
        ).to(model.freq.device)
    halt = HaltProjection(model, True).requires_grad_(False)
    result = fit_gates(model, halt, parts["gate"], 512, 4, gates, raw=True)
    cal = calibrate(model, halt, gates, parts["calibration"], 512, 4, v10_slots)
    state = {k: g.state_dict() for k, g in gates.items()}
    torch.save(
        {
            "states": state,
            "calibration": cal,
            "fit": result,
            "seed": seed,
            "train": len(parts["gate"]) - 1,
        },
        output,
    )
    return result


EXIT_MODES = {
    "none": ("none", 0.2),
    "norm": ("norm", 0.2),
    "linear": ("linear", 0.2),
    "linear_ce": ("linear", 1.0),
    "terminal": ("terminal", 0.2),
    "linear_terminal": ("linear_terminal", 0.2),
}


def exit_screen(model, parts, output):
    from dynamic_100m import HaltProjection
    from train_dynamic_100m import fit_exit, fit_memory

    torch.manual_seed(42)
    base = HaltProjection(model, True).requires_grad_(False)
    fit_memory(model, base, parts["exit"], 512, 4, 256)
    for key, (mode, hard) in EXIT_MODES.items():
        halt = HaltProjection(model, True, "terminal" in mode).requires_grad_(False)
        halt.proj.load_state_dict(base.proj.state_dict())
        fit_exit(model, halt, parts["exit"], 512, 4, mode, hard)
        torch.save(halt.state_dict(), output / f"{key}.pt")
        print("finished", key, flush=True)


def read_exits(model, output):
    from dynamic_100m import HaltProjection

    exits = {"original": HaltProjection(model).requires_grad_(False)}
    for key, (mode, _) in EXIT_MODES.items():
        h = HaltProjection(model, True, "terminal" in mode)
        h.load_state_dict(
            torch.load(output / f"{key}.pt", map_location="cpu", weights_only=True),
            strict=True,
        )
        exits[key] = h.eval().requires_grad_(False)
    return exits


def read_gates(model, path):
    from dynamic_100m import BenefitGate

    obj = torch.load(path, map_location="cpu", weights_only=True)
    gates = {}
    for key, state in obj["states"].items():
        width, features = state["net.0.weight"].shape
        g = BenefitGate(
            model.config.d_model, width, features > model.config.d_model
        ).to(model.freq.device)
        g.load_state_dict(state, strict=True)
        gates[key] = g.eval().requires_grad_(False)
    return gates, obj["calibration"]


@torch.inference_mode()
def screen(model, dev, exits, gates, cal, old, primary="kl", batch=4):
    """Only dev scores are used to compare candidates. No selection on test ranks."""
    from distill_gate_100m import ce
    from dynamic_100m import last_hidden, shallow_logits, shared, vocabulary
    from dynamic_data_100m import BUDGETS
    from dynamic_quality_100m import mixed_logits
    from infer_100m import quota
    from train_dynamic_100m import deep_state

    result = {}
    for x, y in batches(dev, batch, model.freq.device):

        def log(name, logits, targets=y):
            values = ce(logits, targets).sum(dim=1)
            result.setdefault(name, []).append(values)

        first = model.first_pass(x)
        full = torch.ones_like(x, dtype=torch.bool)
        deep = deep_state(model, first)
        base = exits["original"]
        st = base(*first[:2])
        log("k1", model.head(first[1], first[2]))
        log("k2", model.head(deep, first[2]))
        log(
            "k2_private_final",
            vocabulary(model, last_hidden(model, first, st, full, deep, 0.0)),
        )
        predictions = {k: g(*first[:2]) for k, g in gates.items()}
        predictions["old"] = model.gate_scores(first[1])
        for k, halt in exits.items():
            if k not in ("original", "none"):
                log("exit/" + k, shallow_logits(model, first, halt))
        for key in BUDGETS:
            slots = v10_slots(key, x.size(1))
            for name, score in predictions.items():
                if key != "1.40" and name not in (primary, "old"):
                    continue
                cut = old[key] if name == "old" else cal[name]["thresholds"][key]
                active = quota(score, cut, slots, x.size(1))
                log("gate/" + name + "/" + key, model.routed_head(*first, active))
                if key == "1.40" and name in ("old", primary):
                    value = shared(model, first, st, active)
                    for coefficient in (0.0, 0.5):
                        hidden = last_hidden(
                            model, first, st, active, value, coefficient
                        )
                        log(f"final/{name}/{coefficient}", vocabulary(model, hidden))
                if name == primary:
                    for k, h in exits.items():
                        if k == "original" or (
                            key != "1.40" and k in ("linear_ce", "terminal")
                        ):
                            continue
                        log(
                            "combined/" + k + "/" + key,
                            mixed_logits(model, first, h, h(*first[:2]), active),
                        )
    stats = {
        k: torch.cat(v).cpu().double().sum().item() / (len(dev) - 1)
        for k, v in result.items()
    }
    return {"tokens": len(dev) - 1, "primary": primary, "ce": stats}


def causal_screen(model, parts, old, output, windows=1024, seed=42):
    """Paired ablation of exact immediate D and first-order memory labels.

    Use the same D prefix and hard votes for all three labels. These gradients
    price a public write locally. They do not equal exact finite Shapley effects.
    """
    import math

    from dynamic_100m import BenefitGate, HaltProjection
    from dynamic_teacher_100m import linearized_teacher
    from infer_100m import quota
    from train_dynamic_100m import calibrate

    device = model.freq.device
    halt = HaltProjection(model).requires_grad_(False)
    gates = {}
    for name in ("direct", "direct_s", "direct_sc"):
        torch.manual_seed(seed)
        gates[name] = BenefitGate(model.config.d_model, 192).to(device)
    opt = torch.optim.AdamW(
        [p for g in gates.values() for p in g.parameters()], lr=0.003
    )
    examples = parts["gate"][: windows * 512 + 1]
    for i, (x, y) in enumerate(batches(examples, 2, device)):
        with torch.no_grad():
            first = model.first_pass(x)
            votes = quota(model.gate_scores(first[1]), old["1.40"], 205, 512)
        direct, ds, dc = linearized_teacher(model, first, halt, y, votes)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.003 * (
            0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / math.ceil(windows / 2)))
        )
        for gate, label in zip(
            gates.values(), (direct, direct + ds, direct + ds + dc), strict=True
        ):
            z = (label - label.mean()) / (label.std(unbiased=False) + 1e-6)
            (gate(*first[:2]) - z).square().mean().backward()
        opt.step()
        if (i + 1) % 128 == 0:
            print("causal teacher", i + 1, flush=True)
    cal = calibrate(model, halt, gates, parts["calibration"], 512, 4, v10_slots)
    torch.save(
        {
            "states": {k: g.state_dict() for k, g in gates.items()},
            "calibration": cal,
            "seed": seed,
            "train": len(examples) - 1,
        },
        output,
    )


def exact_probe(model, parts, old, windows=32, seed=42):
    """Check D and compare memory approximations with true four-tail interventions."""
    from causal_diag_100m import replay
    from dynamic_100m import HaltProjection
    from dynamic_teacher_100m import linearized_teacher
    from infer_100m import quota

    if model.freq.device.type != "cpu":
        raise ValueError("Use CPU for FP64 tail reductions")
    halt = HaltProjection(model).requires_grad_(False)
    rng = np.random.default_rng(seed)
    rows = []
    for x, y in batches(parts["dev"][: windows * 512 + 1], 1, "cpu"):
        first = model.first_pass(x)
        mask = quota(model.gate_scores(first[1]), old["1.40"], 205, 512)
        d, s, c = linearized_teacher(model, first, halt, y, mask)
        for t in rng.choice(511, 4, replace=False):
            real = replay(model, first, y, mask, int(t))
            rows.append(
                [
                    real["D"],
                    float(d[0, t]),
                    real["phi_S"],
                    float(s[0, t]),
                    real["phi_C"],
                    float(c[0, t]),
                ]
            )
    a = np.array(rows)
    return {
        "windows": windows,
        "samples": len(rows),
        "max_direct_error": float(abs(a[:, 0] - a[:, 1]).max()),
        "mean_exact": a[:, ::2].mean(0).tolist(),
        "mean_local": a[:, 1::2].mean(0).tolist(),
        "s_correlation": float(np.corrcoef(a[:, 2], a[:, 3])[0, 1]),
        "c_correlation": float(np.corrcoef(a[:, 4], a[:, 5])[0, 1]),
    }


@torch.inference_mode()
def feedback_screen(model, parts, halt, gate, causal, causal_cal):
    """Real mixed histories for each horizon. No label-based voting or sorting."""
    from distill_gate_100m import ce
    from dynamic_100m import BudgetFeedback, route
    from dynamic_data_100m import BUDGETS
    from dynamic_quality_100m import mixed_logits
    from train_dynamic_100m import calibrate

    cal = calibrate(
        model, halt, {"kl": gate}, parts["calibration"], 512, 4, v10_slots, horizon=64
    )["kl"]
    curves = {
        k: BudgetFeedback(tuple(cal["quantiles"]), k) if k else None
        for k in (0, 16, 32, 64, 128)
    }
    results = {}
    for x, y in batches(parts["dev"], 4, model.freq.device):
        first = model.first_pass(x)
        scores = gate(*first[:2])
        stops = halt(*first[:2])
        for key in BUDGETS:
            slots = v10_slots(key, 512)
            for horizon, curve in curves.items():
                act = route(scores, cal["thresholds"][key], slots, curve)
                logits = mixed_logits(model, first, halt, stops, act)
                values = ce(logits, y).sum(-1)
                consumed = act.long().cumsum(1) - act.long()
                left = slots - consumed
                forced = (
                    (left == 0) | (left == 512 - torch.arange(512, device=x.device))
                ).sum(1)
                results.setdefault(f"{key}/{horizon}", []).append(
                    torch.stack((values, forced), 1)
                )
        for name, g in causal.items():
            mask = route(g(*first[:2]), causal_cal[name]["thresholds"]["1.40"], 205)
            losses = ce(model.routed_head(*first, mask), y).sum(1)
            results.setdefault(name, []).append(
                torch.stack((losses, torch.zeros_like(losses)), 1)
            )
    report = {}
    for k, v in results.items():
        loss, forced = (
            torch.cat(v).cpu().double().sum(0) / (len(parts["dev"]) - 1)
        ).tolist()
        report[k] = {"ce": loss, "forced": None if k in causal else forced}
    return report, cal


def matched_labels(model, parts, windows=1024):
    """Use the causal-label training slice, same minibatch/initialization, for KL and CE."""
    from distill_gate_100m import ce
    from dynamic_100m import BenefitGate, HaltProjection
    from infer_100m import quota
    from train_dynamic_100m import calibrate, fit_gates

    gates = {}
    for name in ("kl", "gain"):
        torch.manual_seed(42)
        gates[name] = BenefitGate(model.config.d_model, 192).to(model.freq.device)
    h = HaltProjection(model).requires_grad_(False)
    fit_gates(model, h, parts["gate"][: windows * 512 + 1], 512, 2, gates, raw=True)
    cal = calibrate(model, h, gates, parts["calibration"], 512, 4)
    sums = dict.fromkeys(gates, 0.0)
    with torch.inference_mode():
        for x, y in batches(parts["dev"], 4, model.freq.device):
            first = model.first_pass(x)
            for name, g in gates.items():
                mask = quota(g(*first[:2]), cal[name]["thresholds"]["1.40"], 205, 512)
                sums[name] += (
                    ce(model.routed_head(*first, mask), y).cpu().double().sum().item()
                )
    return {k: v / (len(parts["dev"]) - 1) for k, v in sums.items()}


@torch.inference_mode()
def private_read_screen(model, parts, gate, cal, windows=128):
    """Hold deterministic votes fixed. Also compute conditional expected loss of §12.4.

    Writers are even-numbered positive votes of a frozen external gate, chosen
    before any random private reads. The loss tables for read candidates therefore
    remain fixed. Scores use calibration statistics only.
    """
    from distill_gate_100m import ce
    from dynamic_100m import BudgetFeedback, route
    from exact_loop_100m import ExactLoopLM, linear_marginals

    wrapper = ExactLoopLM(model).requires_grad_(False)
    curve = BudgetFeedback.from_calibration(cal)
    source = parts["dev"][: windows * 512 + 1]
    rows = {n: [] for n in (0, 102, 205)}
    for x, y in batches(source, 2, model.freq.device):
        first = model.first_pass(x)
        scores = gate(*first[:2])
        active = route(scores, cal["thresholds"]["1.40"], 205, curve)
        for n, windows_for_n in rows.items():
            if n == 205:
                fixed = ce(model.routed_head(*first, active), y)
                windows_for_n.append(fixed.cpu())
                continue
            writes = (
                (active & (active.long().cumsum(1) % 2 == 0))
                if n
                else torch.zeros_like(active)
            )
            if not (writes.sum(1) == n).all():
                raise RuntimeError("Unexpected public write count")
            e = wrapper(x, writes=writes)
            data = torch.stack(
                [ce(e.shallow, y), ce(e.deep, y), scores, active, writes], -1
            )
            windows_for_n.append(data.cpu())
    result = {}
    for n, values in rows.items():
        z = torch.cat(values, 0).double()
        if n == 205:
            result[str(n)] = {"deterministic_ce": float(z.mean())}
            continue
        shallow, deep, scores, requested, public = z.unbind(-1)
        mask = ~public.bool()
        candidates = scores[mask].view(len(scores), -1)
        expected = {}
        for scale in (1, 4, 12):
            probs = linear_marginals(
                (candidates - cal["thresholds"]["1.40"]) * scale, 205 - n
            )
            all_probs = public.masked_scatter(mask, probs)
            if not torch.allclose(
                all_probs.sum(1),
                torch.full_like(all_probs[:, 0], 205),
                atol=1e-9,
                rtol=0,
            ):
                raise RuntimeError("Invalid expected compute")
            expected[str(scale)] = float(
                (shallow + all_probs * (deep - shallow)).mean()
            )
        result[str(n)] = {
            "deterministic_ce": float((shallow + requested * (deep - shallow)).mean()),
            "linear_expected_ce_by_score_scale": expected,
        }
    return {"windows": windows, "slots": 205, "by_writes": result}


def mixed_teacher_screen(model, parts, halt, gate, cal, out, windows=1024):
    """Price a private read under the actual public history using soft K2 targets.

    For the memory terms differentiate the cross-entropy against the full-depth
    teacher. These are derivatives, not the values of a finite intervention.
    The guide is frozen and sees no targets during routing.
    """
    import math
    import time

    from dynamic_100m import BenefitGate, BudgetFeedback, route, shallow_logits
    from dynamic_teacher_100m import counterfactual_logits
    from train_dynamic_100m import calibrate, deep_state

    gates = {}
    device = model.freq.device
    for key in ("raw", "adapted", "private", "soft_d", "soft_s", "soft_sc"):
        torch.manual_seed(42)
        gates[key] = BenefitGate(model.config.d_model, 192).to(device)
    optim = torch.optim.AdamW(
        [p for g in gates.values() for p in g.parameters()], lr=0.003
    )
    curve = BudgetFeedback.from_calibration(cal)
    start = time.monotonic()
    step_count = math.ceil(windows / 2)
    for i, (x, _) in enumerate(batches(parts["gate"][: windows * 512 + 1], 2, device)):
        with torch.no_grad():
            first = model.first_pass(x)
            votes = route(gate(*first[:2]), cal["thresholds"]["1.40"], 205, curve)
            log2 = (
                model.head(deep_state(model, first), first[2]).float().log_softmax(-1)
            )
            teacher = log2.exp()
            labels = {}
            for name in ("raw", "adapted"):
                if name == "raw":
                    log1 = model.head(*first[1:]).float().log_softmax(-1)
                else:
                    log1 = shallow_logits(model, first, halt).float().log_softmax(-1)
                labels[name] = (teacher * (log2 - log1)).sum(-1).clamp_min(0)
                del log1
            del log2
        sw = votes.float().requires_grad_(True)
        cw = votes.float().requires_grad_(True)
        a, b = counterfactual_logits(model, first, halt, sw, cw)
        la = a.log_softmax(-1)
        lb = b.log_softmax(-1)
        with torch.no_grad():
            labels["private"] = (lb.exp() * (lb - la)).sum(-1)
            direct = (teacher * (lb - la)).sum(-1)
        log_chosen = torch.where(votes.unsqueeze(-1), lb, la)
        s, c = torch.autograd.grad((teacher * log_chosen).sum(), (sw, cw))
        labels.update(soft_d=direct, soft_s=direct + s, soft_sc=direct + s + c)
        del log_chosen, la, lb, teacher, a, b
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]["lr"] = 0.003 * (
            0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / step_count))
        )
        for name, g in gates.items():
            label = labels[name]
            z = (label - label.mean()) / (label.std(unbiased=False) + 1e-6)
            (g(*first[:2]) - z).square().mean().backward()
        optim.step()
        if i % 64 == 0:
            print("soft causal", i, round(time.monotonic() - start, 2), flush=True)
    stats = calibrate(
        model, halt, gates, parts["calibration"], 512, 4, v10_slots, horizon=64
    )
    torch.save(
        {
            "states": {k: g.state_dict() for k, g in gates.items()},
            "calibration": stats,
            "windows": windows,
        },
        out,
    )
    return compare_gates(model, parts, halt, gates, stats)


@torch.inference_mode()
def compare_gates(model, parts, halt, gates, cal):
    from distill_gate_100m import ce
    from dynamic_100m import BudgetFeedback, route
    from dynamic_data_100m import BUDGETS
    from dynamic_quality_100m import mixed_logits

    curves = {k: BudgetFeedback.from_calibration(v) for k, v in cal.items()}
    records = {}
    for x, y in batches(parts["dev"], 4, model.freq.device):
        first = model.first_pass(x)
        stops = halt(*first[:2])
        for name, g in gates.items():
            scores = g(*first[:2])
            for key in BUDGETS:
                active = route(
                    scores,
                    cal[name]["thresholds"][key],
                    v10_slots(key, 512),
                    curves[name],
                )
                loss = ce(mixed_logits(model, first, halt, stops, active), y)
                records.setdefault(f"{name}/{key}", []).append(loss.sum(1))
    return {
        k: float(torch.cat(v).cpu().double().sum()) / (len(parts["dev"]) - 1)
        for k, v in records.items()
    }


def scale_split(streams, windows=16384):
    """Longer pass on two *new* disjoint train slices, same dev and calibration."""
    return d_splits(
        streams,
        exit_windows=windows,
        gate_windows=windows,
        exit_start=33554432,
        gate_start=50331648,
    )


def fit_metadata(model, parts, seed):
    return {
        "exit_windows": (len(parts["exit"]) - 1) // 512,
        "gate_windows": (len(parts["gate"]) - 1) // 512,
        "cal_windows": (len(parts["calibration"]) - 1) // 512,
        "use_base": True,
        "exit": "linear",
        "ridge_windows": 256,
        "hard_weight": 0.2,
        "horizon": 64,
        "width": 192,
        "teacher": "kl",
        "raw_teacher": True,
        "batch": 4,
        "seed": seed,
        "device": str(model.freq.device),
        "dtype": "torch.float32",
        "torch": str(torch.__version__),
    }


def fit_selected(model, parts, target, *, seed=42):
    """One clean run of the exact training functions shipped for 100M."""
    import time

    from dynamic_100m import BenefitGate, HaltProjection
    from dynamic_data_100m import save_policy
    from train_dynamic_100m import calibrate, fit_exit, fit_gates, fit_memory

    torch.manual_seed(seed)
    halt = HaltProjection(model, True).requires_grad_(False)
    torch.manual_seed(seed)
    gate = BenefitGate(model.config.d_model, 192).to(model.freq.device)
    fit = fit_metadata(model, parts, seed)
    initial = time.monotonic()
    fit_memory(model, halt, parts["exit"], 512, 4, 256)
    fit["ridge_seconds"] = time.monotonic() - initial
    print("ridge", fit["ridge_seconds"], flush=True)
    fit["exit_fit"] = fit_exit(
        model, halt, parts["exit"], 512, 4, "linear", 0.2, progress=256
    )
    fit["exit_seconds"] = time.monotonic() - initial - fit["ridge_seconds"]
    print("exit", fit["exit_seconds"], fit["exit_fit"], flush=True)
    fit["teacher_fit"] = fit_gates(
        model, halt, parts["gate"], 512, 4, {"kl": gate}, raw=True, progress=256
    )
    fit["gate_seconds"] = (
        time.monotonic() - initial - fit["exit_seconds"] - fit["ridge_seconds"]
    )
    print("gate", fit["gate_seconds"], fit["teacher_fit"], flush=True)
    cal = calibrate(
        model, halt, {"kl": gate}, parts["calibration"], 512, 4, v10_slots, horizon=64
    )["kl"]
    fit["seconds"] = time.monotonic() - initial
    save_policy(target, branch_meta(), halt, gate, cal, fit)
    return halt, gate, cal, fit


def branch_meta():
    sig = torch.load(
        D_WEIGHTS / "backbone/latest.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )["signature"]
    return {"checkpoint_sha256": D_HASH, "data_sha256": sig["manifest_sha"], "seq": 512}


@torch.inference_mode()
def scale_comparison(model, parts, short, long):
    """Same 256 dev windows and 2x2 combinations of the two fitted artifacts."""
    from distill_gate_100m import ce
    from dynamic_100m import shallow_logits

    stats = {}
    for label, h in (("short", short[0]), ("long", long[0])):
        opts = {"short": short[1], "long": long[1]}
        cal = {"short": short[2], "long": long[2]}
        current = compare_gates(model, parts, h, opts, cal)
        sums = [
            ce(shallow_logits(model, model.first_pass(x), h), y).cpu().double().sum()
            for x, y in batches(parts["dev"], 4, model.freq.device)
        ]
        current["k1"] = float(sum(sums)) / (len(parts["dev"]) - 1)
        stats[label] = current
        print(label, current, flush=True)
    return stats


@torch.inference_mode()
def verify_original(model, parts):
    """Independent numerical parity with the original ReZero code, on CPU."""
    import sys

    sys.path.insert(0, str(ROOT.parent))
    try:
        from phase1_lm_gate.core import readout, start
        from phase1_rezero.model import Config as OriginalConfig
        from phase1_rezero.model import ReZero, step
    finally:
        sys.path.pop(0)
    if model.freq.device.type != "cpu":
        raise ValueError("Use FP32 CPU for original code parity")
    state = torch.load(
        D_WEIGHTS / "backbone/latest.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    ref = (
        ReZero(OriginalConfig(**state["signature"]["config"]))
        .eval()
        .requires_grad_(False)
    )
    ref.load_state_dict(state["model"], strict=True)
    result = {}
    for domain in GROUPS:
        ids, _ = next(batches(parts[domain][:114], 1, "cpu"))
        base, rope = start(ref, ids)
        first = ref.loop(base, base, rope, 0)
        common = model.first_pass(ids)
        row = {}
        for name, mask in (
            ("k1", torch.zeros_like(ids, dtype=torch.bool)),
            ("k2", torch.ones_like(ids, dtype=torch.bool)),
            ("mixed", ids % 5 < 2),
        ):
            hidden = step(ref, first, base, rope, 1, mask)
            expected = readout(ref, hidden, rope)
            current = model.routed_head(*common, mask)
            row[name] = float((expected - current).abs().max())
            if not torch.equal(expected, current):
                raise RuntimeError(f"Original D mismatch for {name}: {row[name]}")
        result[domain] = row
    return result


def validation(model, parts, h, g, cal, output):
    from dynamic_data_100m import write_json
    from dynamic_quality_100m import evaluate

    results = {}
    for domain in GROUPS:
        metrics = evaluate(
            model,
            parts[domain],
            512,
            4,
            h,
            g,
            cal,
            seed=42,
            repeats=2000,
            slot_fn=v10_slots,
            shuffle_count=3,
        )
        write_json(output / f"{domain}_windows.json", metrics.pop("window_sums"))
        results[domain] = metrics
        print(
            domain,
            {
                k: [
                    round(row[f], 6)
                    for f in (
                        "ce",
                        "minus_fixed2",
                        "minus_L12",
                        "minus_adapted_L12",
                        "minus_position",
                        "minus_shuffle",
                    )
                ]
                for k, row in metrics["rows"].items()
            },
            flush=True,
        )
    return results


def ablations(model, parts, old, output):
    from dynamic_data_100m import save_policy, write_json

    def record(filename, data):
        write_json(output / filename, data)

    (output / "exits").mkdir()
    fit = gate_screen(model, parts, output / "gates.pt")
    exit_screen(model, parts, output / "exits")
    gates, cal = read_gates(model, output / "gates.pt")
    exits = read_exits(model, output / "exits")
    record("dev.json", screen(model, parts["dev"], exits, gates, cal, old))
    causal_screen(model, parts, old, output / "causal.pt")
    causal, causal_cal = read_gates(model, output / "causal.pt")
    h = exits["linear"]
    g = gates["kl"]
    scores, guide = feedback_screen(model, parts, h, g, causal, causal_cal)
    record("feedback.json", scores)
    save_policy(
        output / "policy.pt",
        branch_meta(),
        h,
        g,
        guide,
        {**fit_metadata(model, parts, 42), "teacher_fit": fit},
    )
    record("short.json", matched_labels(model, parts))
    record("private.json", private_read_screen(model, parts, g, guide))
    record(
        "conditional.json",
        mixed_teacher_screen(model, parts, h, g, guide, output / "conditional.pt"),
    )


@torch.inference_mode()
def confirm(model, parts, short, long):
    """A second train-only dev slice for the fit-size and public-KV checks."""
    from distill_gate_100m import ce
    from dynamic_100m import BudgetFeedback, exit_logits, last_hidden, route, shared
    from train_dynamic_100m import deep_state

    result = scale_comparison(model, parts, short, long)
    values = {}
    for x, y in batches(parts["dev"], 4, model.freq.device):
        f = model.first_pass(x)

        def log(name, logits, y=y):
            values.setdefault(name, []).extend(
                ce(logits, y).cpu().double().mean(1).tolist()
            )

        log("k1", model.head(*f[1:]))
        log("k2", model.head(deep_state(model, f), f[2]))
        for name, (h, g, cal) in (("short", short[:3]), ("long", long[:3])):
            curve = BudgetFeedback.from_calibration(cal)
            mask = route(g(*f[:2]), cal["thresholds"]["1.40"], 205, curve)
            st = h(*f[:2])
            d = shared(model, f, st, mask)
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                hidden = last_hidden(model, f, st, mask, d, fraction, h.last)
                log(f"{name}/{fraction}", exit_logits(model, h, mask, hidden))
    means = {k: float(np.mean(v)) for k, v in values.items()}
    for name in ("short", "long"):
        if abs(means[f"{name}/1.0"] - result[name][f"{name}/1.40"]) > 1e-6:
            raise RuntimeError("Final KV sweep does not reproduce the selected exit")
    return {
        "tokens": len(parts["dev"]) - 1,
        "ce": result,
        "public_final_140": means,
        "per_window_ce": values,
    }


def main(argv=None):
    import argparse
    import platform

    from bench_dynamic_100m import audit, benchmark, sequential_sample
    from dynamic_data_100m import load_policy, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "baseline",
            "screen",
            "fit",
            "scale",
            "confirm",
            "audit",
            "quality",
            "speed",
            "probe",
        ),
    )
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--data", type=Path, default=D_DATA)
    p.add_argument("--policy", type=Path)
    p.add_argument("--alternative", type=Path, help="Long policy for 'confirm'")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=4)
    a = p.parse_args(argv)
    if a.out.exists() or not 1 <= a.threads <= 3 or a.repeats < 1:
        p.error(
            "Use 1–3 CPU threads, at least one timing repeat and a new output directory"
        )
    if a.stage in ("audit", "probe") and a.device != "cpu":
        p.error("FP32 parity and finite-difference probes require CPU")
    if a.stage in ("quality", "audit", "speed", "confirm") and a.policy is None:
        p.error("This stage needs --policy")
    if a.stage == "confirm" and a.alternative is None:
        p.error(
            "Use --policy for the 4096-window run and --alternative for the 16384-window run"
        )
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    m, streams, old = load_d(a.device, a.data)
    parts = scale_split(streams) if a.stage == "scale" else d_splits(streams)
    if a.stage == "confirm":
        parts = d_splits(
            streams,
            dev_start=67108864,
            dev_windows=256,
            exit_windows=16384,
            gate_windows=16384,
            exit_start=33554432,
            gate_start=50331648,
        )
    a.out.mkdir(parents=True, exist_ok=False)
    meta = {
        **branch_meta(),
        "entropy_sha256": GATE_HASH,
        "device": a.device,
        "hardware": platform.machine(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "files": json.loads((a.data / "manifest.json").read_text())["files"],
        "n": {k: len(ids) - 1 for k, ids in parts.items()},
    }
    if a.policy is not None:
        meta["policy_sha256"] = sha(a.policy)
        h, g, cal, _fit = load_policy(a.policy, m, branch_meta())
        meta["policy_fit"] = _fit
    if a.stage == "confirm":
        meta.update(confirmation_start=67108864, alternative_sha256=sha(a.alternative))
    write_json(a.out / "metadata.json", meta)
    if a.stage == "baseline":
        result = baseline(m, streams, old)
    elif a.stage == "probe":
        result = {
            "parity": verify_original(m, parts),
            "causal": exact_probe(m, parts, old),
        }
    elif a.stage == "confirm":
        other = load_policy(a.alternative, m, branch_meta())
        result = confirm(m, parts, (h, g, cal), other)
    elif a.stage == "screen":
        ablations(m, parts, old, a.out)
        return
    elif a.stage in ("fit", "scale"):
        trained = fit_selected(m, parts, a.out / "policy.pt")
        result = {"fit": trained[3], "policy_sha256": sha(a.out / "policy.pt")}
        if a.policy is not None:
            result["ce"] = scale_comparison(m, parts, (h, g, cal), trained)
    elif a.stage == "audit":
        result = {"original": verify_original(m, parts), "cache": {}, "sequential": {}}
        for domain in GROUPS:
            result["cache"][domain] = audit(m, parts[domain], h, g, cal, length=512)
            result["sequential"][domain] = sequential_sample(
                m, parts[domain], h, g, cal, length=512
            )
            print("verified", domain, flush=True)
    elif a.stage == "quality":
        result = validation(m, parts, h, g, cal, a.out)
    else:
        result = benchmark(
            m,
            parts,
            h,
            g,
            cal,
            contexts=(128, 512),
            steps=128,
            prompts=3,
            repeats=a.repeats,
        )
    if sha(D_WEIGHTS / "backbone/latest.pt") != D_HASH or (
        a.policy is not None and sha(a.policy) != meta["policy_sha256"]
    ):
        raise RuntimeError("Inputs changed during the run")
    write_json(a.out / "results.json", result)
    return result


if __name__ == "__main__":
    main()
