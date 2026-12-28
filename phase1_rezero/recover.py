"""Recover the V8 summary from completed, independently checked checkpoints."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from phase1_rezero.train import (
    finalize, records, verify_plan, verify_budget, C, RUN, NEW, V6, ROOT, sha, N, T, G
)


def main():
    assert not (ROOT / 'training.json').exists()
    assert sha(V6) == '01a77aa2fbc063537686b2b92e2e3891e816c55c1341e43f2e75dd241db26cb1'
    prior = json.loads(V6.read_text())
    meta = json.loads((NEW / 'manifest.json').read_text())
    assert prior['data'] == {k:v for k,v in meta.items() if k != 'groups'}
    assert all(sha(NEW / k) == v for k,v in meta['files'].items())
    verify_budget()
    b, c = records(RUN['B']), records(C)
    verify_plan(b)
    verify_plan(c)
    out = Path('runs') / C
    result = json.loads((out / 'summary.json').read_text())
    assert result['run'] == C
    for tag, name in [('iso','iso.pt'),('final','latest.pt')]:
        p = result[tag]
        i = p['step']
        state = torch.load(out / name, map_location='cpu', weights_only=True)
        sig = state['signature']
        assert sig['branch'] == 'C' and sig['base_sha'] == meta['parent_sha']
        assert sig['manifest_sha'] == sha(NEW / 'manifest.json')
        assert state['step'] == 6104 + i and state['tokens_seen'] == 6104 * G + p['tokens']
        assert p['alpha'] == state['model']['alpha'].tolist() == c[i-1]['alpha']
        assert p['k_counts'] == dict(Counter(str(r['k']) for r in c[:i]))
        assert all(p[k] == v for k,v in json.loads(json.dumps(state['info'])).items())
        assert all(p[k] == c[i-1][k] for k in ('step','tokens','flops','train_seconds'))
        assert len(p['skips']) == c[i-1]['skips']
        del state
    result['recovery'] = dict(original_train_sha256=sha(ROOT / 'train.py.orig'),
        reason='Integer K keys vs JSON string keys after both checkpoints were saved')
    finalize(result, b, meta, np.random.default_rng(42).permutation(N // T), prior)


if __name__ == '__main__':
    main()
