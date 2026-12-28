import torch
from src.model import LM, Config
from phase1_rezero.model import build, initial_check, step, start, load


def make():
    torch.manual_seed(42)
    cfg = Config(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        vocab_size=128,
        use_depth_emb=True,
        use_input_injection=True,
    )
    old = LM(cfg)
    x = torch.randint(128, (2, 32))
    opt = torch.optim.AdamW(old.parameters())
    old(x, x).backward()
    opt.step()
    state = dict(
        signature=dict(config=vars(cfg)),
        model=old.state_dict(),
        optimizer=opt.state_dict(),
    )
    m, o, ref = build(state, "cpu")
    return old, opt, m, o, ref, x


def test_identity_and_state():
    old, opt, m, o, ref, x = make()
    assert torch.equal(old(x), m(x))
    assert m.gate.item() != 0 and not m.depth[2:].any() and not m.alpha.any()
    for name, p in old.named_parameters():
        q = m.get_parameter(name)
        for key, v in opt.state[p].items():
            z = o.state[q][key]
            if name == "depth" and z.ndim:
                assert not z[2:].any()
                z = z[:2]
            assert torch.equal(z, v)
    with torch.no_grad():
        m.depth[2:].normal_()
        m.gate.fill_(-0.157)
    initial_check(m, ref, x)


def test_grad_and_reload(tmp_path):
    _, _, m, o, ref, x = make()
    for k in (1, 2, 3, 4):
        m.loops = k
        o.zero_grad()
        m(x, x).backward()
        assert all(p.grad is not None for p in m.parameters())
        assert m.alpha.grad.ne(0).tolist() == [k >= 3, k >= 4]
        o.step()
    assert m.alpha.ne(0).all()
    path = tmp_path / "model.pt"
    torch.save(
        dict(signature=dict(branch="C", config=vars(m.config)), model=m.state_dict()),
        path,
    )
    assert torch.equal(m(x), load(path, 4)(x))


def test_masked_step_and_whole_residual():
    _, _, m, _, ref, x = make()
    with torch.no_grad():
        m.alpha.copy_(torch.tensor([0.35, -0.17]))
        m.depth[2:].normal_()
    base, rope = start(m, x)
    active = x % 2 == 0
    h = base
    for i in range(4):
        y = h + m.gate * base + m.depth[i]
        for b in m.blocks[1:-1]:
            y = b(y, rope)
        expected = y if i < 2 else h + m.alpha[i - 2] * (y - h)
        assert torch.equal(m.loop(h, base, rope, i), expected)
        assert torch.equal(step(m, h, base, rope, i, torch.ones_like(active)), expected)
        z = step(m, h, base, rope, i, active)
        assert torch.equal(z[~active], h[~active])
        h = expected
