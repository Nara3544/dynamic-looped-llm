"""Select all six policies on the original 10-token validation split and seal them."""

import argparse
import json

import torch

from fit import original, validate
from local_gate import CKPT, OUT, A, Gate, body, digest, sr

MODES = ("fixed", "variable")
LIMIT = 1.77
GRID = (0.0, -0.0625, -0.125, -0.25, -0.375, -0.5, -0.75, -1.0, -1.5, -2.0, -3.0, -5.0)
RULE = "Prefer K<=1.77; maximize accuracy_pct(all)+accuracy_pct(d4)-1.5*K, then minimize final CE, then K."


def rank(row):
    return (
        max(0.0, row["k"] - LIMIT),
        -row["hard"] - row["all"] + 1.5 * row["k"],
        row["ce"],
        row["k"],
    )


def select(mode, seed, val, device):
    model = body(seed, device)
    v = (torch.from_numpy(val[0]).to(device), *val[1:])
    table = []
    for path in sorted((OUT / "candidates").glob(f"*-{mode}-{seed}-*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["seed"] == seed and saved["mode"] == mode
        gate = Gate(**saved["config"])
        gate.load_state_dict(saved["weights"])
        gate.to(device).eval()
        # Stop expanding a side at its first out-of-budget point.
        for th in GRID:
            row = validate(model, gate, v, th)
            table.append(dict(candidate=path.name, **row))
            if row["k"] > LIMIT:
                break
        if th == 0:
            for pos in (-t for t in GRID[1:]):
                row = validate(model, gate, v, pos)
                table.append(dict(candidate=path.name, **row))
                if row["k"] <= LIMIT:
                    break
        print(path.stem, len(table), min(table, key=rank), flush=True)
    best = min(table, key=rank)
    saved = torch.load(
        OUT / "candidates" / best["candidate"], map_location="cpu", weights_only=True
    )
    saved.update(threshold=best["threshold"], val=best)
    dest = CKPT / f"{mode}-{seed}.pt"
    torch.save(saved, dest)
    record = {
        "choice": best,
        "table": table,
        "sha256": digest(dest),
        "body_sha256": saved["body_sha256"],
        "recipe": saved["recipe"],
        "history": saved["history"],
    }
    (OUT / f"val-{mode}-{seed}.json").write_text(json.dumps(record, indent=2) + "\n")


def seal():
    manifest = {
        "rule": RULE,
        "val_sha256": json.loads((A / "data.json").read_text())["splits"]["val"][
            "sha256"
        ],
        "runs": {},
    }
    for mode in MODES:
        for seed in sr.SEEDS:
            key = f"{mode}-{seed}"
            path = OUT / f"val-{key}.json"
            row = json.loads(path.read_text())
            assert row["choice"] == min(row["table"], key=rank)
            assert row["sha256"] == digest(CKPT / f"{key}.pt")
            manifest["runs"][key] = {
                "val_file_sha256": digest(path),
                "checkpoint_sha256": row["sha256"],
                "choice": row["choice"],
            }
    (OUT / "locked.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=sr.SEEDS)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.seal:
        seal()
    else:
        torch.set_num_threads(2)
        val = original()["val"]
        for mode in args.modes:
            for seed in args.seeds:
                select(mode, seed, val, "mps")
