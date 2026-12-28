"""Keep data50 intact and mix in 150M new FineWeb tokens."""
import argparse, hashlib, json, random, re, shutil
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from scripts.prepare_data import clean, digest, records

old, new = Path("data50"), Path("data200")
manifest = json.loads((old/"manifest.json").read_text())
sources = manifest["sources"]
assert manifest["seed"] == 42
for name in ["tokenizer.json", "train.bin", *["val_"+s+".bin" for s in sources]]:
    assert hashlib.sha256((old/name).read_bytes()).hexdigest() == manifest[name]
new.mkdir()
for f in [old/"tokenizer.json", *old.glob("val_*.bin")]:
    shutil.copyfile(f, new/f.name)
tok = Tokenizer.from_file(str(new/"tokenizer.json"))
excluded = {h for s in sources.values() for split in s["group_hashes"] for h in split}
seen, added = set(), set()
extra = np.empty(150000000, dtype="<u2")
n = docs = 0
args = argparse.Namespace(dummy=False, input_dir=None, seed=42)
for work, raw in records("general", args):
    text = clean(raw)
    key = digest(text.casefold())
    if len(text)<100 or key in seen:
        continue
    seen.add(key)
    group = re.sub(r"\s+", " ", str(work).casefold()).strip()
    h = digest(group)
    if h in excluded or int(digest("42"+group),16)%20 == 0:
        continue
    added.add(h)
    docs += 1
    ids = (tok.encode(text).ids+[0])[:len(extra)-n]
    extra[n:n+len(ids)] = ids
    n += len(ids)
    if n//5000000 != (n-len(ids))//5000000:
        print("added",n,flush=True)
    if n == len(extra):
        break
assert n == len(extra)
base = np.fromfile(old/"train.bin",dtype="<u2")
assert len(base)==50000000
chunks = [a[i:i+4096] for a in (base,extra) for i in range(0,len(a),4096)]
random.Random(42).shuffle(chunks)
with (new/"train.bin").open("wb") as f:
    for part in chunks:
        f.write(part.tobytes())
g = sources["general"]
g["train_tokens"] += n
g["available_encoded_tokens"] += n
g["group_hashes"][0].extend(sorted(added))
g["documents"][0] += docs
manifest["train.bin"] = hashlib.sha256((new/"train.bin").read_bytes()).hexdigest()
manifest["base_sha256"] = hashlib.sha256((old/"train.bin").read_bytes()).hexdigest()
(new/"manifest.json").write_text(json.dumps(manifest))
stats = {k:dict(tokens=v["train_tokens"],share=v["train_tokens"]/200000000,
                passes=v["train_tokens"]/v["available_encoded_tokens"]) for k,v in sources.items()}
(new/"stats.json").write_text(json.dumps(stats,indent=2))
print(stats,flush=True)
