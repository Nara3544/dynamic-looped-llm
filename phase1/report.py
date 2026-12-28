import json
from pathlib import Path as P

display = print

report=json.loads(P("runs/report200.json").read_text())
for name in ("A-small","B2_plus"):
    run=report[name]
    for i,srcs in run["curve"].items():
        for src,v in srcs.items():
            display(f'RES {name} {i} {src} {v["ce"]:.7f} {v["ppl"]:.7f}')
            if name=="B2_plus" and i=="6104":
                for j in [1,2]:
                    display("RES DIAG "+src+" "+str(j)+" "+" ".join("%.7f"%v[f"loop{j}_{k}"] for k in ["ce","l2","cos"]))
    for k,v in run.items():
        if k not in ("curve","sample"):
            display(f"RES {name} {k} {v}")
    for pos in range(0,len(run["sample"]),72):
        display(f'RES {name} sample {pos} '+run["sample"][pos:pos+72])
    display("RES CKPT "+name+" "+str((P("runs")/(name+"-200M")/"latest.pt").stat().st_size))
