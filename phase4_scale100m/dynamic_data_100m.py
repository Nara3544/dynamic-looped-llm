"""Shared data, model and policy IO for the two-exit experiment."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from distill_gate_100m import dataset
from dynamic_100m import BenefitGate, BudgetFeedback, HaltProjection
from infer_100m import inference_model, load_model
from train_section import sha

BUDGETS = ("1.30", "1.40", "1.50")
FORMAT = "dynamic-two-exit-v1"


def batches(stream, batch, device, seq):
    """Use one preceding token and score every remaining token, including tails."""
    if batch < 1 or seq < 1 or len(stream) < 2:
        raise ValueError("Expected positive batch, context and number of predictions")
    full, rem = divmod(len(stream) - 1, seq)
    for i in range(0, full, batch):
        rows = min(batch, full - i)
        z = torch.tensor(
            stream[i * seq : (i + rows) * seq + 1].astype("int64"), device=device
        )
        yield z[:-1].view(rows, seq), z[1:].view(rows, seq)
    if rem:
        z = torch.tensor(stream[-rem - 1 :].astype("int64"), device=device)[None]
        yield z[:, :-1], z[:, 1:]


def slots(key, width):
    return round((float(key) - 1) * width)


def verify_snapshot(checkpoint, root, expected):
    """Optional protection against selecting the wrong completed fixed run."""
    if expected is None:
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    size = json.loads((root / "manifest.json").read_text())["shard_tokens"]
    if (
        expected < 1
        or expected % size
        or state.get("branch") != "fixed"
        or state.get("section") != str(expected // size)
        or state.get("cursor") != size
        or state.get("complete") is not True
        or state.get("metrics", {}).get("tokens") != expected
    ):
        raise ValueError(f"Expected a completed fixed checkpoint at {expected} tokens")


def model_and_data(
    checkpoint, root, device, exit_windows, gate_windows, cal_windows, expected=None
):
    if min(exit_windows, gate_windows, cal_windows) < 1:
        raise ValueError("Need nonempty training and calibration splits")
    digest = sha(checkpoint)
    verify_snapshot(checkpoint, root, expected)
    model, sig = load_model(checkpoint, device)
    if sha(checkpoint) != digest:
        raise ValueError("Checkpoint changed while loading")
    if sig.get("variant", "looped") != "looped" or sig["seq"] < 2:
        raise ValueError("Need a LoopedLM and sequence length >= 2")
    seq = sig["seq"]
    parts = dataset(root, sig, exit_windows + gate_windows, cal_windows)
    train = parts.pop("train")
    parts.update(exit=train[: exit_windows * seq], gate=train[exit_windows * seq :])
    # Reinstate the initial EOS independently at every split, as in distill_gate.
    from distill_gate_100m import check_disjoint

    check_disjoint(parts, seq)
    if any(int(x.max()) >= model.config.vocab_size for x in parts.values()):
        raise ValueError("Out-of-vocabulary input")
    parts = {k: np.concatenate((np.zeros(1, dtype="<u2"), v)) for k, v in parts.items()}
    return (
        model,
        parts,
        {"checkpoint_sha256": digest, "data_sha256": sig["data"], "seq": seq},
    )


def precision(model, halt):
    """Apply the existing CUDA BF16 convention only after fitting."""
    net = inference_model(model)
    return net, halt.to(net.embed.weight.dtype).eval().requires_grad_(False)


def validate_policy(halt, gate, cal, seq):
    for module in (halt, gate):
        if not all(torch.isfinite(v).all() for v in module.parameters()):
            raise ValueError("Nonfinite policy")
    if (
        len(cal["position"]) != seq
        or set(cal["thresholds"]) != set(BUDGETS)
        or not all(
            math.isfinite(v) for v in [*cal["thresholds"].values(), *cal["position"]]
        )
        or bool(cal.get("horizon")) != ("quantiles" in cal)
    ):
        raise ValueError("Missing or nonfinite calibration data")
    BudgetFeedback.from_calibration(cal)


def save_policy(path, meta, halt, gate, calibration, fit):
    validate_policy(halt, gate, calibration, meta["seq"])
    json.dumps(fit, allow_nan=False)
    record = {
        "format": FORMAT,
        **meta,
        "use_base": halt.use_base,
        "own_last": halt.last is not None,
        "halt": halt.state_dict(),
        "extra": gate.extra,
        "width": gate.net[0].out_features,
        "gate": gate.state_dict(),
        "calibration": calibration,
        "fit": fit,
    }
    with path.open("xb") as stream:
        torch.save(record, stream)


def load_policy(path, model, meta):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("format") != FORMAT or any(
        obj.get(key) != value for key, value in meta.items()
    ):
        raise ValueError("Policy and checkpoint, data, or context do not match")
    halt = HaltProjection(model, obj["use_base"], obj["own_last"])
    gate = BenefitGate(model.config.d_model, obj["width"], obj["extra"]).to(
        model.freq.device
    )
    for module, key in ((halt, "halt"), (gate, "gate")):
        module.load_state_dict(obj[key], strict=True)
        module.eval().requires_grad_(False)
    cal = obj["calibration"]
    validate_policy(halt, gate, cal, meta["seq"])
    return halt, gate, cal, obj["fit"]


def write_json(path, value):
    content = json.dumps(value, allow_nan=False, indent=2, ensure_ascii=False)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
