"""Render private, self-contained Python kernels. No Kaggle API calls."""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
STAGES = json.loads((HERE / "stages.json").read_text())
RUNNER = """
from pathlib import Path
import subprocess,sys,torch

if torch.cuda.device_count()!=2:
    raise RuntimeError("Request a T4 pair before running this script")
work=Path('/kaggle/working')
inputs=Path('/kaggle/input')
def only(filename):
    files=list(inputs.rglob(filename))
    if len(files)!=1:
        raise RuntimeError(f"Expected one {filename} under {inputs}, got {files}")
    return files[0]
for name,text in code.items():
    (work/name).write_text(text)
args=['--data',str(only('section1.bin').parent),'--out',str(work),'--amp','fp16','--micro','2',
      '--minutes',str(minutes),'--section',section,'--branch',branch]
if resume:
    args+=['--resume',str(only('latest.pt'))]
if bench:
    args+=['--benchmark','20']
subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
                'train_section.py',*args],cwd=work,check=True)
"""


def pack(root, owner, dataset, stage, previous=None, suffix="", minutes=230):
    section, branch, parent = STAGES[stage]
    if not re.fullmatch("[a-z0-9-]+", owner) or not re.fullmatch(
        "(-[a-z0-9-]+)?", suffix
    ):
        raise ValueError("Use lowercase owner and optional -suffix")
    if not 0 < minutes <= 660:
        raise ValueError("Leave time for persistence")
    if stage == "s0" and previous:
        raise ValueError("Benchmark starts fresh")
    if previous is None and parent:
        previous = f"{owner}/phase4-{parent}"
    label = stage + suffix
    meta = json.loads(
        (HERE / "kernel-metadata.json")
        .read_text()
        .replace("OWNER", owner)
        .replace("STAGE", label)
    )
    if previous == meta["id"]:
        raise ValueError("Use a different suffix for a continuation kernel")
    meta.update(
        dataset_sources=[dataset], kernel_sources=[previous] if previous else []
    )
    dest = root / label
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    code = {
        name: (HERE.parent / name).read_text()
        for name in ["train_section.py", "model_100m.py"]
    }
    params = {
        "code": code,
        "section": section,
        "branch": branch,
        "resume": bool(previous),
        "bench": stage == "s0",
        "minutes": minutes,
    }
    script = "".join(f"{key} = {value!r}\n" for key, value in params.items()) + RUNNER
    (dest / "relay.py").write_text(script)
    print(dest, meta["id"], meta["kernel_sources"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("kernels"))
    p.add_argument("--owner", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--previous", help="explicit owner/kernel-slug")
    p.add_argument("--suffix", default="")
    p.add_argument("--minutes", type=int, default=230)
    a = p.parse_args()
    if (a.previous or a.suffix) and not a.stage:
        p.error("Use --stage with a custom predecessor or suffix")
    for stage in [a.stage] if a.stage else STAGES:
        pack(a.out, a.owner, a.dataset, stage, a.previous, a.suffix, a.minutes)
