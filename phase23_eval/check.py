"""Validate the published metrics against evaluation sample sizes."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root / "results.json").read_text())
for name, experiment in data.items():
    assert experiment == json.loads((root / f"{name}.json").read_text())
    if "history" in experiment:
        rows = experiment["history"]["4000"]
        assert set(rows) == set("23456")
        for row in rows.values():
            hist = row["histogram"]
            assert len(hist) == 4 and sum(hist) == row["n"]
            assert sum(i * n for i, n in enumerate(hist, 1)) / row["n"] == row["loops"]
            assert (row["accuracy"] * row["n"]).is_integer()
    else:
        models = experiment.get("models", experiment)
        assert len(models) == 3 and len({m["params"] for m in models.values()}) == 1
        for model in models.values():
            assert set(model["rows"]) == set("23456")
            for k, row in model["rows"].items():
                acc = row.get("accuracy", row)
                assert len(acc) == 1 or set(acc) == {"1", "2", "3", "4", "6", "8"}
                n = row.get("n", 120 if k == "2" and name == "control_state" else 1024)
                assert all(
                    0 <= v <= 1 and abs(v * n - round(v * n)) < 1e-4
                    for v in acc.values()
                )
print("Verified", len(data), "experiments")
