"""Validate completed continuation runs and emit both a summary and lossless JSON chunks."""

import base64
import hashlib
import json
import math
import zlib
from pathlib import Path


def export(display):
    f = Path("phase1_finishing/results.json")
    obj = json.loads(f.read_text())
    assert obj["A"]["iso"]["flops"] == obj["B"]["iso"]["flops"] == 23724918306766848
    for b in ("A", "B"):
        branch = obj[b]
        root = Path("runs") / branch["run"]
        rows = [
            json.loads(line)
            for line in (root / "metrics.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 3052 and all(i == r["step"] for i, r in enumerate(rows, 1))
        assert rows[-1]["tokens"] == branch["final"]["tokens"] == 100000000
        assert rows[-1]["flops"] == branch["final"]["flops"]
        assert rows[branch["iso"]["step"] - 1]["flops"] == branch["iso"]["flops"]
        assert all(
            (root / file).stat().st_size > 300000000 for file in ["iso.pt", "latest.pt"]
        )
        for pt in ("iso", "final"):
            r = branch[pt]
            display(
                f"{b} {pt} {r['tokens']:,} tokens | {r['flops']:.6e} FLOPs | {r['train_seconds']:.2f} s | {r['tps']:.0f} tok/s"
            )
            for k, v in r["val"].items():
                line = []
                for key in ("general", "modern_phil", "classic_phil"):
                    s = v[key]
                    assert math.isclose(math.exp(s["ce"]), s["ppl"])
                    line.append(f"{s['ce']:.5f} / {s['ppl']:.2f}")
                display(f"{b} {pt} K={k}  " + "    ".join(line))
    payload = f.read_bytes()
    text = base64.b64encode(zlib.compress(payload, 9)).decode()
    display(f"ENDCHECK {len(text)} " + hashlib.sha256(payload).hexdigest())
    for i in range(0, len(text), 80):
        display(f"X300_{i // 80:04d}_{text[i : i + 80]}")
