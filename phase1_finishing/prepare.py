"""Build a fresh FineWeb-Edu continuation with the V5 tokenizer and held-out files."""
import hashlib, json, re, shutil
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from scripts.prepare_data import SOURCES, clean, digest

OLD = Path('data200')
NEW = Path('data_finishing100')
BASE = Path('runs/B2_plus-200M/latest.pt')
VAL = ['val_'+s+'.bin' for s in SOURCES]
SIZE = 100_000_000

def sha(f):
    with f.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def keys(ids, width=512):
    for i in range(0,len(ids)-width+1,width):
        yield hashlib.sha256(ids[i:i+width].tobytes()).digest()

def prepare():
    from datasets import load_dataset
    assert BASE.stat().st_size == 332213773
    m = json.loads((OLD/'manifest.json').read_text())
    for name in ['tokenizer.json','train.bin',*VAL]:
        assert sha(OLD/name)==m[name]
    print('V5 verified',sha(BASE),flush=True)
    assert not NEW.exists()
    tmp = Path('data_finishing100.tmp')
    tmp.mkdir(exist_ok=True)
    for name in ['tokenizer.json',*VAL]:
        shutil.copyfile(OLD/name,tmp/name)
        assert sha(tmp/name)==m[name]
    tok = Tokenizer.from_file(str(tmp/'tokenizer.json'))
    excluded = {h for s in m['sources'].values() for split in s['group_hashes'] for h in split}
    forbidden = set()
    for name in ['train.bin',*VAL]:
        forbidden.update(keys(np.memmap(OLD/name,mode='r',dtype='<u2')))
    seen, added = set(),set()
    # Revisit the old stream to reject old normalized text, even under a new URL.
    ds = load_dataset('HuggingFaceFW/fineweb-edu','sample-10BT',split='train',streaming=True)
    ids = np.empty(SIZE+1,dtype='<u2')
    n = rejected = 0
    for j,row in enumerate(ds):
        if j%25000==0: print('scanned',j,'tokens',n,flush=True)
        text = clean(row['text'])
        key = digest(text.casefold())
        if len(text)<100 or key in seen: continue
        seen.add(key)
        group = re.sub(r'\s+',' ',row['url'].split('?')[0].casefold()).strip()
        h = digest(group)
        if h in excluded or h in added or int(digest('42'+group),16)%20==0: continue
        t = (tok.encode(text).ids+[0])[:len(ids)-n]
        ids[n:n+len(t)] = t
        blocks = list(keys(ids[n//512*512:n+len(t)]))
        if len(set(blocks))!=len(blocks) or not forbidden.isdisjoint(blocks):
            rejected+=1
            continue
        forbidden.update(blocks)
        added.add(h)
        n+=len(t)
        if n==len(ids): break
    assert n==SIZE+1 and not added.intersection(excluded)
    ids.tofile(tmp/'train.bin')
    info = dict(seed=42, source='FineWeb-Edu sample-10BT',documents=len(added),
                groups=sorted(added),rejected_windows_docs=rejected,targets=SIZE,
                parent_sha=sha(BASE),old_train_sha=m['train.bin'],
                files={name:sha(tmp/name) for name in ['tokenizer.json','train.bin',*VAL]})
    (tmp/'manifest.json').write_text(json.dumps(info))
    tmp.rename(NEW)
    print('READY100',n,len(added),rejected,flush=True)

if __name__=='__main__': prepare()
