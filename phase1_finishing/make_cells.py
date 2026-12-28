import pathlib

P = pathlib.Path
init = 'import os,json,pathlib,subprocess,sys; P=pathlib.Path; os.chdir(os.environ.get("PROJECT_ROOT", ".")); from IPython.display import display; '


def cell(name, body):
    P(name + ".cell").write_text(init + "exec(" + repr(body) + ")")


def scripts(names):
    return 'P("phase1_finishing").mkdir(exist_ok=True)\n' + "".join(
        f'P("phase1_finishing/{name}.py").write_text({P(name + ".py").read_text()!r})\n'
        for name in names
    )


cell(
    "prepare",
    scripts(["prepare"])
    + """display("SOURCE100 "+str(P("runs/B2_plus-200M/latest.pt").stat().st_size))
import importlib.metadata as md
display("VERS100 "+str([md.version(k) for k in ["datasets","tokenizers","torch"]]))
with open("phase1_finishing/prepare.log","w") as log:
    prep100=subprocess.Popen([sys.executable,"-u","-m","phase1_finishing.prepare"],stdout=log,stderr=subprocess.STDOUT)
display("START100 "+str(prep100.pid))""",
)
cell(
    "status",
    """for f in sorted(P("phase1_finishing").glob("*.log")):
 for line in f.read_text().splitlines()[-5:]:display("LOG100 "+line[:100])""",
)
cell(
    "train",
    scripts(["branch", "test_finish", "train"])
    + """assert not any(P("runs").glob("B2_plus-300M-*"))
display("QUEUED300")
with open("phase1_finishing/train.log","w") as log:
    job300=subprocess.Popen(["bash","-c","timeout 1500 bash -c \\"until test -f data_finishing100/manifest.json; do sleep 4; done\\" && OMP_NUM_THREADS=1 python -m pytest -q phase1_finishing/test_finish.py && torchrun --standalone --nproc_per_node=2 -m phase1_finishing.train"],stdout=log,stderr=subprocess.STDOUT)
display("STARTED300 "+str(job300.pid))""",
)
cell(
    "watch",
    """for f in sorted(P("phase1_finishing").glob("*.log")):
 for line in f.read_text().splitlines()[-3:]:display("LIVE300 "+line[:100])""",
)
cell(
    "errors",
    """for line in P("phase1_finishing/train.log").read_text().splitlines()[-120:]:
 if not line.startswith("W") and len(line)>3: display("FAIL300 "+line[:100])""",
)
cell(
    "inspect",
    """import hashlib
for f in ["src/model.py","scripts/prepare_data.py","scripts/train.py"]:
 display("HASH300 "+f+" "+hashlib.sha256(P(f).read_bytes()).hexdigest())
for f in P("data200").glob("val*"):display("VAL300 "+f.name+" "+str(f.stat().st_size//2))
for f in P("runs").glob("*/latest.pt"):display("CK300 "+str(f)+" "+str(f.stat().st_size))
display("PREP300 "+str(prep100.poll()))""",
)
# Kaggle's long single-line text inputs can lose characters. Check the exact payload.
import base64, hashlib, zlib, ast

p = P("train.cell")
body = ast.parse(p.read_text()).body[-1].value.args[0].value
body = body.replace('assert not any(P("runs").glob("B2_plus-300M-*"))\n', "")
body = 'assert not any(P("runs").glob("B2_plus-300M-*"))\n' + body
data = base64.b64encode(zlib.compress(body.encode(), 9)).decode()
p.write_text(
    init
    + "import zlib,base64,hashlib; payload=zlib.decompress(base64.b64decode("
    + repr(data)
    + ")); assert hashlib.sha256(payload).hexdigest()=="
    + repr(hashlib.sha256(body.encode()).hexdigest())
    + "; exec(payload)"
)
p.write_text(
    p.read_text().replace(
        "; exec(payload)",
        '; display("BUNDLE300 "+str(len(payload))); exec(payload) if "job300" not in globals() else display("Existing job "+str(job300.pid))',
    )
)
cell(
    "export", P("export.py").read_text() + "\nassert job300.poll()==0\nexport(display)"
)
cell('summary',scripts(['load_model'])+P('export.py').read_text().split('    payload = f.read_bytes()')[0]+'''
assert job300.poll()==0
display("Phase 1 | held-out CE / PPL | general, modern philosophy, classic philosophy")
export(display)
obj=json.loads(P("phase1_finishing/results.json").read_text())
for b,k in [("A","2"),("B","1"),("B","4")]:
    item=obj[b]["final"]
    display("Sample "+b+" K="+k+"  "+item["val"][k]["sample"])
for name in ["A-50M","B2-50M","A-small-50M","B2_plus-50M","A-small-200M","B2_plus-200M"]:
    f=P("runs")/name/"latest.pt"
    display("Retained "+name+" "+str(f.stat().st_size))
display("COMPLETED300 "+hashlib.sha256(P("phase1_finishing/results.json").read_bytes()).hexdigest())''')
