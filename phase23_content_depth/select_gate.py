"""Make a single final selection before evaluating on test."""

import json
import shutil

from phase23_content_depth.fit import rank
from phase23_content_depth.model import prior
from phase23_content_depth.tasks import HERE, SEEDS


def select(seed):
    ste = json.loads((HERE / f"val-{seed}.json").read_text())
    assert prior.digest(HERE / f"gate-{seed}.pt") == ste["gate_sha256"]
    assert prior.digest(HERE / f"body-{seed}.pt") == ste["body_sha256"]
    rows = [dict(ste["best"], file=f"gate-{seed}.pt")]
    for kind in ("policy", "marginal", "search"):
        rows += json.loads((HERE / f"{kind}-{seed}.json").read_text())
    best = min(rows, key=lambda r: rank(r, ste["forced_val"]["4"]))
    path = HERE / f"selected-{seed}.pt"
    shutil.copyfile(HERE / best["file"], path)
    return {
        "seed": seed,
        "body_sha256": ste["body_sha256"],
        "gate_sha256": prior.digest(path),
        "best": best,
    }


if __name__ == "__main__":
    records = [select(seed) for seed in SEEDS]
    (HERE / "selection.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))
