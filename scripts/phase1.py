"""Run from the project root after extend200, on T4 x2."""
import hashlib, json, subprocess, sys
from pathlib import Path
import torch

points = (1526,3052,4578,6104)
data = Path("data200")
assert (data/"train.bin").stat().st_size == 400000000
assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
for name, sha in json.loads((data/"manifest.json").read_text()).items():
    if name.endswith((".json",".bin")):
        assert hashlib.sha256((data/name).read_bytes()).hexdigest()==sha
source = Path("scripts/train.py").read_text()
test = "step % a.eval_every == 0"
assert source.count(test)==1
Path("scripts/train200.py").write_text(source.replace(test,test+" or step in "+repr(points)))
results = {}
for name, variant, flags in [("A-small","A-small",[]),("B2_plus","B2",["--use-depth-emb","--use-input-injection"])]:
    out = Path("runs")/(name+"-200M")
    out.mkdir()
    cmd = ["torchrun","--standalone","--nproc_per_node=2","-m","scripts.train200","--data",str(data),"--out",str(out),"--variant",variant,"--seed","42","--eval-every","100",*flags]
    print(cmd,flush=True)
    with (out/"train.log").open("w") as log:
        subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    rows = [json.loads(x) for x in (out/"metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows]==list(range(1,6105))
    last = rows[-1]
    assert last["tokens_seen"]==6104*32768 and last["world"]==2
    ck = torch.load(out/"latest.pt",map_location="cpu",weights_only=False)
    assert ck["step"]==6104
    sample = subprocess.check_output([sys.executable,"-m","scripts.generate",str(out/"latest.pt"),"--data",str(data),"--tokens","48"],text=True)
    results[name]=dict(curve={i:rows[i-1]["val"] for i in points},sample=sample,
        gate=ck["model"]["gate"].item() if flags else None,
        seconds=last["elapsed_sec"],gpu_hours=last["gpu_hours"],tps=last["tokens_seen"]/last["elapsed_sec"],
        peak=max(r["peak_vram_gib"] for r in rows),skip_rate=last["skip_rate"],
        nonfinite=[r["step"] for r in rows if r["nonfinite"]])
    (out/"summary.json").write_text(json.dumps(results[name],indent=2,allow_nan=False))
a,b = [r["curve"] for r in results.values()]
results["delta"]={i:{s:{k:b[i][s][k]-a[i][s][k] for k in ("ce","ppl")} for s in a[i]} for i in points}
Path("runs/report200.json").write_text(json.dumps(results,indent=2,allow_nan=False))
print("DONE200",flush=True)
