"""Portable inference files. Run after the report has been generated."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

out = Path(__file__).resolve().parent
base = out.parent
paths = [
    base / "state_reset.py",
    base / "A/metrics.json",
    *(base / "A").glob("VariableLooped-*.pt"),
    out / "local_gate.py",
    out / "replay.py",
    out / "locked.json",
    out / "results.json",
    *(out / "checkpoints").glob("*.pt"),
    *out.glob("*.npz"),
]
with ZipFile(out / "step-c-inference.zip", "w", compression=ZIP_DEFLATED) as bundle:
    for path in sorted(paths):
        bundle.write(path, path.relative_to(base))
with ZipFile(out / "step-c-inference.zip") as bundle:
    assert bundle.testzip() is None
