"""Quick original-val diagnostic for logit calibration."""

import sys

import torch

from fit import original, validate
from local_gate import OUT, load

torch.set_num_threads(2)
x, y, d = original()["val"]
val = (torch.from_numpy(x[:2048]).to("mps"), y[:2048], d[:2048])
for path in sorted((OUT / "candidates").glob(sys.argv[1])):
    m, g, _ = load(path, "mps")
    for th in [0, -0.5, -1, -1.5, -2, -3, -4, -6, -8, -10]:
        res = validate(m, g, val, th)
        print(
            path.stem,
            th,
            *(round(res[k], 4) for k in ("k", "k4", "all", "hard", "ce")),
            flush=True,
        )
        if res["k"] > 1.85:
            break
